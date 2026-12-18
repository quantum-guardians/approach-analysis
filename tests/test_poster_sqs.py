"""Exercise the poster queue boundary without contacting AWS."""

import argparse
import json
from unittest.mock import Mock

import boto3
import pytest
from botocore.stub import Stubber

from src.commands import poster_batch as pb
from src.commands.poster_batch import cli, sqs, tasks

URL = "https://sqs.us-east-1.amazonaws.com/123456789012/poster"


def parse(*args):
    parser = argparse.ArgumentParser()
    pb.register_parser(parser.add_subparsers())
    return parser.parse_args(["poster-batch", *args])


def test_default_redis_and_explicit_override(monkeypatch):
    monkeypatch.delenv("POSTER_QUEUE_BACKEND", raising=False)
    monkeypatch.setattr(cli, "get_redis_client", lambda url: object())
    args = parse("enqueue", "--queue", "trial")
    assert cli._make_queue(args).queue_name == "trial"
    monkeypatch.setenv("POSTER_QUEUE_BACKEND", "sqs")
    assert isinstance(cli._make_queue(parse("worker", "--queue-backend", "redis")), pb.RedisTaskQueue)


@pytest.mark.parametrize("url", ["", URL + ".fifo"])
def test_reject_missing_or_fifo_url(url):
    with pytest.raises(ValueError, match="standard queue"):
        cli._make_queue(parse("worker", "--queue-backend", "sqs", "--sqs-queue-url", url))


def test_sqs_uses_queue_retry_policy():
    with pytest.raises(ValueError, match="redrive"):
        cli._make_queue(parse("enqueue", "--queue-backend", "sqs", "--sqs-queue-url", URL,
                              "--max-attempts", "4"))


def test_cli_sqs_roundtrip(monkeypatch):
    client = Mock()
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: client)
    monkeypatch.setattr(cli, "get_s3_client", lambda: client)
    monkeypatch.setattr(tasks, "run_task", lambda task: {"value": 1})
    monkeypatch.setenv("POSTER_QUEUE_BACKEND", "sqs")
    monkeypatch.setenv("POSTER_SQS_QUEUE_URL", URL)
    args = parse("enqueue", "--sizes", "8", "--num-graphs", "1", "--algorithms", "raw_sa")
    args.func(args)
    sent = client.send_message.call_args.kwargs
    assert sent["QueueUrl"] == URL
    assert "max_attempts" not in json.loads(sent["MessageBody"])
    client.receive_message.return_value = {"Messages": [{
        "Body": sent["MessageBody"], "ReceiptHandle": "receipt",
        "Attributes": {"ApproximateReceiveCount": "2"},
    }]}
    args = parse("worker", "--max-tasks", "1", "--s3-bucket", "bucket")
    args.func(args)
    assert [c[0] for c in client.method_calls] == [
        "send_message", "receive_message", "put_object", "delete_message",
    ]
    data = json.loads(client.put_object.call_args.kwargs["Body"])
    assert data["task"]["attempt"] == 2
    assert data["task"]["s3_key"] == client.put_object.call_args.kwargs["Key"]
    client.delete_message.assert_called_once_with(QueueUrl=URL, ReceiptHandle="receipt")


def test_storage_failure_leaves_message_for_redelivery(monkeypatch):
    client = Mock()
    task = pb.build_task(8, 0, 42, "raw_sa", "run", 3)
    client.receive_message.return_value = {"Messages": [{
        "Body": json.dumps(task), "ReceiptHandle": "receipt",
        "Attributes": {"ApproximateReceiveCount": "1"},
    }]}
    store = Mock()
    store.put_json.side_effect = OSError("write failed")
    monkeypatch.setattr(tasks, "run_task", lambda task: {})
    with pytest.raises(OSError, match="write failed"):
        pb.run_worker(pb.SqsTaskQueue(client, URL), store, max_tasks=1)
    client.delete_message.assert_not_called()
    client.send_message.assert_not_called()


def test_long_poll_split_and_visibility_renewal():
    client = boto3.client("sqs", region_name="us-east-1", aws_access_key_id="test",
                          aws_secret_access_key="test")
    queue = pb.SqsTaskQueue(client, URL)
    with Stubber(client) as stub:
        for wait in (20, 3):
            stub.add_response("receive_message", {}, {
                "QueueUrl": URL, "MaxNumberOfMessages": 1, "WaitTimeSeconds": wait,
                "VisibilityTimeout": sqs.VISIBILITY_SECONDS,
                "AttributeNames": ["ApproximateReceiveCount"],
            })
        assert queue.subscribe(Mock(), block_timeout=23) == 0
        stub.add_response("change_message_visibility", {}, {
            "QueueUrl": URL, "ReceiptHandle": "r", "VisibilityTimeout": sqs.VISIBILITY_SECONDS,
        })
        stop = Mock()
        stop.wait.side_effect = [False, True]
        queue._renew(stop, "r")
        stub.assert_no_pending_responses()

"""Amazon SQS standard queue for poster tasks."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

from src.commands.poster_batch.queue import TaskHandler
from src.commands.poster_batch.schema import DEFAULT_VISIBILITY_TIMEOUT, decode_task, task_payload

logger = logging.getLogger(__name__)
VISIBILITY_SECONDS = 300


def get_sqs_client() -> Any:
    import boto3

    return boto3.client("sqs", region_name=os.getenv("AWS_REGION"))


class SqsTaskQueue:
    def __init__(self, client: Any, queue_url: str):
        self.client = client
        self.queue_url = queue_url

    def enqueue(self, tasks: list[dict[str, Any]]) -> int:
        for task in tasks:
            # SQS redrive policy owns retries, not the Redis retry counter.
            payload = {key: value for key, value in task.items() if key != "max_attempts"}
            self.client.send_message(QueueUrl=self.queue_url, MessageBody=task_payload(payload))
        return len(tasks)

    def _receive(self, timeout: int) -> dict[str, Any] | None:
        if timeout < 0:
            raise ValueError("block timeout cannot be negative")
        while True:
            wait = min(timeout, 20) if timeout else 20
            response = self.client.receive_message(
                QueueUrl=self.queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=wait,
                VisibilityTimeout=VISIBILITY_SECONDS,
                AttributeNames=["ApproximateReceiveCount"],
            )
            if response.get("Messages"):
                return response["Messages"][0]
            if timeout:
                timeout -= wait
                if not timeout:
                    return None

    def _renew(self, stop: Event, receipt: str) -> None:
        while not stop.wait(VISIBILITY_SECONDS // 3):
            try:
                self.client.change_message_visibility(
                    QueueUrl=self.queue_url,
                    ReceiptHandle=receipt,
                    VisibilityTimeout=VISIBILITY_SECONDS,
                )
            except Exception:
                logger.exception("SQS visibility renewal failed; duplicate delivery is possible")

    def subscribe(
        self,
        handler: TaskHandler,
        max_tasks: int | None = None,
        block_timeout: int = DEFAULT_VISIBILITY_TIMEOUT,
    ) -> int:
        processed = 0
        while max_tasks is None or processed < max_tasks:
            message = self._receive(block_timeout)
            if message is None:
                break
            receipt = message["ReceiptHandle"]
            task = decode_task(message["Body"])
            task["attempt"] = int(message["Attributes"]["ApproximateReceiveCount"])
            stop = Event()
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(self._renew, stop, receipt)
                try:
                    handler(task)
                finally:
                    stop.set()
            # Handler errors propagate without acknowledging a failed computation or S3 write.
            self.client.delete_message(QueueUrl=self.queue_url, ReceiptHandle=receipt)
            processed += 1
        return processed

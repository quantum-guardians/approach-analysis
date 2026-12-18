# 2026-12-18 — poster-batch Redis와 SQS 선택 지원

- Date: 2026-12-18
- GitHub Issue: #43
- Status: Validated locally

## Goal
작업 생성기와 워커에서 같은 설정으로 작업 큐 선택.

## Non-goals
AWS 자원 생성, 실험 알고리즘 변경, S3 결과 형식 변경.

## Context / Constraints
기존 Redis 기본값과 Queue 인터페이스, mr2s-module 0.1.4 유지.

## Approach (Checklist)
- [x] **Step 0: Recon** Redis 테스트 8개 통과
- [x] **Step 1: Implementation** SQS 표준 큐 어댑터와 CLI 추가
- [x] **Step 2: Tests** 저장 후 삭제, 실패 시 재전달, 가시성 갱신, CLI 확인
- [x] **Step 3: Rollout / Rollback** 생성기와 워커 설정 전환 및 복귀 방법 문서화

## Validation
- **Commands to run:** python -m pytest tests/ -q
- **Expected output:** Redis 및 SQS 테스트 통과
- Linux (WSL), Python 3.11 — 177 passed. Windows — 173 passed, 기존 fork 테스트 4개 실패.
- enqueue, worker 도움말 확인. AWS 호출은 모의 테스트로 검증.

## Risks & Rollback
- **Risks:** 중복 수신, 장시간 실행, DLQ 설정 누락
- **Rollback steps:** 신규 등록을 멈추고 대기 작업을 처리한 뒤 두 프로세스 모두 Redis로 전환

## Open Questions
없음

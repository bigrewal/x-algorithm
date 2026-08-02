import asyncio
import logging
import multiprocessing
import traceback
from multiprocessing import Process
from queue import Empty, Queue
from threading import Event

from tenacity import retry, stop_after_attempt, wait_incrementing

from grox.config.config import TaskGeneratorType, grox_config
from grox.generators.jsonl_generator import LocalJsonlTaskGenerator
from grox.generators.task_generator import PriorityTaskGenerator, TaskGenerator
from grox.monitor.metrics import Metrics
from grox.result_sinks.jsonl_sink import LocalJsonlResultSink
from grox.schedules.context import ScheduleContext
from grox.schedules.init import init_proc
from grox.schedules.types import TaskPayload, TaskResult


logger = logging.getLogger(__name__)


class Dispatcher:
    def __init__(self, context: ScheduleContext):
        self.config = grox_config.dispatcher
        self.context = context
        self._task_queue: Queue[TaskPayload] = context["task_queue"]
        self._resp_queue: Queue[TaskResult] = context["resp_queue"]
        self._shutdown_event: Event = context["shutdown_event"]
        self._queue_connection_shutdown_event: Event = context[
            "queue_connection_shutdown_event"
        ]
        self._process = None

    def _event_is_set(self, event: Event, name: str) -> bool:
        try:
            return event.is_set()
        except Exception:
            logger.error("Error checking %s event, assuming shutdown", name)
            return True

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_incrementing(start=1, increment=3, max=9),
    )
    async def _init_run(self) -> None:
        await init_proc("dispatcher")
        self._in_flights: set[str] = set()
        self._task_generator = self._get_task_generators()
        await self._task_generator.start()
        self._result_sink = LocalJsonlResultSink(
            grox_config.result_sink.output_file
        )
        await self._result_sink.start()

    def _get_task_generators(self) -> TaskGenerator:
        generators: list[tuple[TaskGenerator, int]] = []
        for config in self.config.task_generators:
            if config.type != TaskGeneratorType.LOCAL_JSONL:
                raise ValueError(f"Unsupported local generator: {config.type}")
            generators.append(
                (
                    LocalJsonlTaskGenerator(config.max_qps, config.input_file),
                    config.weight,
                )
            )
        return PriorityTaskGenerator(generators)

    async def _submit_task(self, payload: TaskPayload) -> None:
        self._in_flights.add(payload.payload_id)
        Metrics.gauge("dispatcher.inflight.count").set(len(self._in_flights))
        self._task_queue.put(payload)
        logger.info(
            "Submitted local task %s with plans %s",
            payload.payload_id,
            sorted(eligibility.value for eligibility in payload.eligibilities),
        )

    async def _fill_loop(self) -> None:
        logger.info("Starting fill loop")
        while not self._event_is_set(self._shutdown_event, "shutdown"):
            try:
                async for payload in self._task_generator.poll():
                    if payload is None:
                        await asyncio.sleep(0.01)
                        continue
                    while len(self._in_flights) >= self.config.max_in_flight:
                        await asyncio.sleep(0.01)
                    await self._submit_task(payload)
            except Exception:
                logger.error("Error polling local tasks: %s", traceback.format_exc())

    async def _poll_result(self) -> TaskResult | None:
        try:
            return self._resp_queue.get(block=False)
        except Empty:
            return None
        except Exception:
            logger.error("Failed to poll result: %s", traceback.format_exc())
            return None

    @staticmethod
    def _result_summary(result: TaskResult) -> str:
        parts = [
            f"{item.category.value}={item.positive} (score={item.score})"
            for item in result.content_categories
        ]
        parts.extend(
            f"reply_score={item.score} ({item.reason})"
            for item in result.reply_ranking_results
        )
        if result.text_embedding is not None:
            parts.append(f"text_embedding={len(result.text_embedding)} dimensions")
        if result.safety_annotations is not None:
            parts.append(
                f"safety_violations={len(result.safety_annotations.violatedPolicies)}"
            )
        return ", ".join(parts) or "no output"

    async def _persist_terminal_result(self, result: TaskResult) -> None:
        await self._result_sink.write(result)
        self._in_flights.discard(result.task.payload_id)
        Metrics.gauge("dispatcher.inflight.count").set(len(self._in_flights))
        await self._task_generator.ack(result)

    async def _result_loop(self) -> None:
        logger.info("Starting result loop")
        while (
            not self._event_is_set(self._shutdown_event, "shutdown")
            or self._in_flights
        ):
            result = await self._poll_result()
            if result is None:
                await asyncio.sleep(0.01)
                continue
            task = result.task
            if result.success:
                await self._persist_terminal_result(result)
                logger.info(
                    "Task %s completed successfully: %s",
                    task.payload_id,
                    self._result_summary(result),
                )
            elif task.attempt < self.config.max_attempts:
                task.attempt += 1
                logger.warning(
                    "Task %s failed, retrying attempt %s: %s",
                    task.payload_id,
                    task.attempt,
                    result.error,
                )
                await self._submit_task(task)
            else:
                await self._persist_terminal_result(result)
                logger.error(
                    "Task %s failed after %s attempts: %s",
                    task.payload_id,
                    self.config.max_attempts,
                    result.error,
                )
        logger.warning("Result loop finished")

    async def _wait_for_queue_connection_shutdown(self) -> None:
        while not self._event_is_set(
            self._queue_connection_shutdown_event, "queue shutdown"
        ):
            await asyncio.sleep(1)
        await self._task_generator.stop()

    async def _run(self, started_event: Event) -> None:
        await self._init_run()
        started_event.set()
        await asyncio.gather(
            self._fill_loop(),
            self._result_loop(),
            self._wait_for_queue_connection_shutdown(),
        )

    def run(self, started_event: Event) -> None:
        asyncio.run(self._run(started_event))

    async def start(self) -> None:
        logger.info("Starting Grox dispatcher...")
        started_event = multiprocessing.Event()
        self._process = Process(
            target=self.run,
            args=(started_event,),
            name="grox-dispatcher",
        )
        self._process.start()
        if not started_event.wait(self.config.graceful_shutdown_timeout):
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(1)
            raise RuntimeError("Grox dispatcher failed to start")
        logger.info("Grox dispatcher started")

    async def stop(self) -> None:
        logger.warning("Stopping Grox dispatcher...")
        if self._process and self._process.is_alive():
            self._process.join(self.config.graceful_shutdown_timeout)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(1)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(1)
        logger.warning("Dispatcher stopped")

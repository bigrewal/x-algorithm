import time
import asyncio
import logging
import traceback
import multiprocessing
from queue import Empty, Queue
from threading import Event
from multiprocessing import Process

from grox.monitor.logging import Logging
from grox.monitor.metrics import Metrics

from grox.config.config import grox_config
from grox.schedules.init import init_proc
from grox.schedules.types import TaskResult, TaskPayload
from grox.plans.plan_master import PlanMaster
from grox.schedules.context import ScheduleContext

logger = logging.getLogger(__name__)


class Engine:
    def __init__(self, context: ScheduleContext):
        self.config = grox_config.engine
        self.context = context
        self._task_queue: Queue[TaskPayload] = self.context["task_queue"]
        self._resp_queue: Queue[TaskResult] = self.context["resp_queue"]
        self._shutdown_event: Event = self.context["shutdown_event"]
        self._process = None

    def _is_shutdown(self) -> bool:
        try:
            return self._shutdown_event.is_set()
        except BrokenPipeError:
            logger.error("Broken pipe error, assuming shutdown")
            return True
        except Exception:
            logger.error(
                f"Error checking shutdown event, assuming shutdown: {traceback.format_exc()}"
            )
            return True

    async def _init_run(self):
        await init_proc("engine")

    async def _process_task(self, task: TaskPayload) -> TaskResult:
        logger.debug(f"engine started processing task")
        start = time.perf_counter()
        res = await PlanMaster.exec(task)
        end = time.perf_counter()
        logger.debug(f"engine finished processing task in {end - start:.2f} seconds")
        Metrics.histogram("engine.task.processing_time").record(end - start)
        return res

    async def _run_task(self, task: TaskPayload):
        start = time.perf_counter()
        with Metrics.tracer("engine").start_as_current_span("task.root"):
            Logging.set_context(task=task.payload_id)
            if task.post:
                Logging.set_context(post=task.post.id)
            if task.user:
                Logging.set_context(user=task.user.id)
            if task.user_context:
                Logging.set_context(user=task.user_context.user.id)
            try:
                res = await self._process_task(task)
                self._resp_queue.put(res)
                Metrics.counter("engine.task.success.count").add(1)
            except Exception as e:
                logger.error(f"failed to process task, error: {traceback.format_exc()}")
                self._resp_queue.put(
                    TaskResult(
                        task=task,
                        success=False,
                        error=str(e),
                        task_started_at=start,
                        task_finished_at=time.perf_counter(),
                    )
                )
                Metrics.counter("engine.task.failed.count").add(1)

    async def _poll_task(self) -> TaskPayload | None:
        logger.debug(f"engine polling task, queue size: {self._task_queue.qsize()}")
        try:
            task = self._task_queue.get(block=False)
            logger.debug(f"engine received task: {task.payload_id}")
            Metrics.counter("engine.task.received.count").add(1)
            return task
        except Empty:
            logger.debug("engine polling task returned None")
            return None
        except BrokenPipeError:
            logger.error("Broken pipe error, shutting down")
            return None
        except Exception:
            logger.error(f"failed to poll task: {traceback.format_exc()}")
            return None

    async def _run(self, started_event: Event):
        await self._init_run()
        started_event.set()
        pending: set[asyncio.Task] = set()
        try:
            while not self._is_shutdown() or not self._task_queue.empty():
                task = await self._poll_task()
                if task is None:
                    await asyncio.sleep(0.1)
                    continue
                running_task = asyncio.create_task(self._run_task(task))
                pending.add(running_task)
                running_task.add_done_callback(pending.discard)
            if pending:
                logger.info("Engine draining %s in-flight tasks", len(pending))
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            logger.warning("engine stopped")

    def run(self, started_event: Event):
        asyncio.run(self._run(started_event))

    async def start(self):
        logger.info("Starting Grox engine...")
        started_event = multiprocessing.Event()
        self._process = Process(
            target=self.run, args=(started_event,), name="grox-engine"
        )
        self._process.start()
        started = started_event.wait(self.config.graceful_shutdown_timeout)
        if not started:
            exitcode = self._process.exitcode
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(1)
            raise RuntimeError(
                f"Grox engine failed to start within {self.config.graceful_shutdown_timeout}s"
                + (f" (exitcode={exitcode})" if exitcode is not None else "")
            )
        logger.info("Grox engine started")

    async def stop(self):
        logger.warning("Stopping Grox engine...")
        if self._process and self._process.is_alive():
            self._process.join(self.config.graceful_shutdown_timeout)
            if self._process.is_alive():
                logger.warning("Engine did not stop gracefully, terminating")
                self._process.terminate()
                self._process.join(1)
            if self._process.is_alive():
                logger.warning("Engine did not terminate, killing")
                self._process.kill()
                self._process.join(1)
        else:
            logger.warning("Engine process is not alive, skipping join")
        logger.warning("Engine stopped")

import signal
import asyncio
import logging

from dotenv import load_dotenv

load_dotenv(".env.local")

from grox.engine import Engine
from grox.dispatcher import Dispatcher
from grox.config.config import grox_config
from grox.schedules.init import init_proc
from grox.schedules.context import (
    cleanup,
    new_context,
    shutdown_context,
    queue_connection_shutdown_context,
)

logger = logging.getLogger(__name__)
shutdown = asyncio.Event()


async def serve():
    await init_proc("main")
    logger.info(f"Starting grox server...")
    context = new_context()
    engine = Engine(context)
    dispatcher = Dispatcher(context)
    started_services = []

    event_loop = asyncio.get_running_loop()
    event_loop.add_signal_handler(signal.SIGINT, lambda: shutdown.set())
    event_loop.add_signal_handler(signal.SIGTERM, lambda: shutdown.set())

    try:
        await engine.start()
        started_services.append(engine)
        await dispatcher.start()
        started_services.append(dispatcher)
        logger.info("Grox server started")
        await shutdown.wait()
    finally:
        logger.warning("Grox server shutting down...")
        try:
            queue_connection_shutdown_context(context)
        except Exception:
            logger.warning("Failed to signal queue connection shutdown", exc_info=True)
        await asyncio.sleep(grox_config.dispatcher.graceful_shutdown_timeout)

        try:
            shutdown_context(context)
        except Exception:
            logger.warning("Failed to signal shutdown context", exc_info=True)
        await asyncio.gather(
            *(service.stop() for service in reversed(started_services)),
            return_exceptions=True,
        )
        try:
            cleanup()
        except Exception:
            logger.warning("Failed to cleanup schedule context", exc_info=True)
        logger.warning("Grox server stopped")


if __name__ == "__main__":
    asyncio.run(serve())

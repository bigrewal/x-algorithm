from __future__ import annotations

import asyncio
import logging

from fastembed import TextEmbedding

from grox.config.config import grox_config


logger = logging.getLogger(__name__)


class LocalTextEmbedder:
    _model: TextEmbedding | None = None

    @classmethod
    def _get_model(cls) -> TextEmbedding:
        if cls._model is None:
            config = grox_config.text_embedding
            logger.info("Loading local text embedding model %s", config.model_name)
            kwargs = {"model_name": config.model_name}
            if config.cache_dir:
                kwargs["cache_dir"] = config.cache_dir
            cls._model = TextEmbedding(**kwargs)
        return cls._model

    @classmethod
    async def embed(cls, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Cannot embed an empty post")

        def encode() -> list[float]:
            vector = next(iter(cls._get_model().passage_embed([text])))
            return vector.tolist()

        return await asyncio.to_thread(encode)

"""Local CPU ONNX multilingual embedding engine (0 GB VRAM)."""

from typing import Protocol


class Embedder(Protocol):
    """Interface for text embedding providers (local ONNX or future cloud)."""

    def embed_passage(self, text: str) -> list[float]:
        """Embed a document/memory passage for storage."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query for recall."""
        ...


class MultilingualEmbedder:
    """Lazy-loaded paraphrase-multilingual-MiniLM-L12-v2 running on CPU ONNXRuntime."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_passage(self, text: str) -> list[float]:
        """Embed a memory passage on CPU ONNX."""
        model = self._get_model()
        vec = next(model.embed([text]))
        return [float(x) for x in vec]

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query on CPU ONNX."""
        model = self._get_model()
        vec = next(model.embed([text]))
        return [float(x) for x in vec]


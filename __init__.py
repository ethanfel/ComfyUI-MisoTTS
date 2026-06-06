from .nodes import MisoTTSModelLoader, MisoTTSGenerate, MisoTTSEpubLoader

NODE_CLASS_MAPPINGS = {
    "MisoTTSModelLoader": MisoTTSModelLoader,
    "MisoTTSGenerate": MisoTTSGenerate,
    "MisoTTSEpubLoader": MisoTTSEpubLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MisoTTSModelLoader": "MisoTTS Model Loader",
    "MisoTTSGenerate": "MisoTTS Generate",
    "MisoTTSEpubLoader": "MisoTTS EPUB Loader",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

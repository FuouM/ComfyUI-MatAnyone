from .run import MatAnyoneVideo, MatAnyone2Video, MatAnyoneEVideo, SolidColorBatched

NODE_CLASS_MAPPINGS = {
    "MatAnyone": MatAnyoneVideo,
    "MatAnyone2": MatAnyone2Video,
    "MatAnyoneE": MatAnyoneEVideo,
    "SolidColorBatched": SolidColorBatched,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MatAnyone": "MatAnyone",
    "MatAnyone2": "MatAnyone2",
    "MatAnyoneE": "MatAnyone-E",
    "SolidColorBatched": "Solid Color Batched",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

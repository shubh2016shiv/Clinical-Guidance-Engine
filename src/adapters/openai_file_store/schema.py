"""The data the file store returns."""

from dataclasses import dataclass


@dataclass(frozen=True)
class UploadedFileInfo:
    """What an uploaded file is called and how big it is."""

    # The name given at upload time, which is the name shown in citations.
    filename: str
    size_bytes: int

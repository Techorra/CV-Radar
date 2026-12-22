"""Discovery and reading of the hiring ad and CVs, exposed as agent tools."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import re
from collections.abc import Callable
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from PIL import Image, ImageOps
from pypdf import PdfReader

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGE_SIDE = 2000
MAX_CV_CHARS = 15_000
MIN_CV_CHARS = 50
#: Location setting that turns the location filter off.
ANYWHERE = "anywhere"


class InputError(ValueError):
    """The ad or a CV is missing or cannot be used."""


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_ad_image(ad_dir: Path, ad_image: Path | None = None) -> Path:
    """Return ``ad_image`` if given, else the most recently modified image in ``ad_dir``."""
    if ad_image is not None:
        if not ad_image.is_file():
            raise InputError(f"Ad image not found: {ad_image}")
        if ad_image.suffix.lower() not in IMAGE_SUFFIXES:
            raise InputError(f"Unsupported ad image type: {ad_image.name}")
        return ad_image
    images = (
        [p for p in ad_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if ad_dir.is_dir()
        else []
    )
    if not images:
        raise InputError(
            f"No hiring ad image in {ad_dir}. Add a {', '.join(sorted(IMAGE_SUFFIXES))} file."
        )
    newest = max(images, key=lambda p: p.stat().st_mtime)
    if len(images) > 1:
        logger.info("%d ad images found; using the newest: %s", len(images), newest.name)
    return newest


def ad_image_data_url(path: Path) -> str:
    """Normalise any supported image to a size-limited JPEG data URL."""
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, Image.DecompressionBombError) as error:
        raise InputError(f"Cannot read ad image {path.name}: {error}") from error
    canvas = Image.new("RGB", image.size, "white")  # keeps transparent PNGs legible
    canvas.paste(image, mask=image.getchannel("A"))
    canvas.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def list_cvs(cv_dir: Path) -> list[str]:
    """List PDFs in ``cv_dir`` and its subdirectories as relative POSIX paths."""
    if not cv_dir.is_dir():
        raise InputError(f"CV folder not found: {cv_dir}")
    root = cv_dir.resolve()
    return sorted(
        path.relative_to(cv_dir).as_posix()
        for path in cv_dir.rglob("*")
        if path.suffix.lower() == ".pdf"
        and path.is_file()
        and path.resolve().is_relative_to(root)
    )


def resolve_cv(cv_dir: Path, filename: str) -> Path:
    """Resolve a CV filename, refusing anything outside ``cv_dir``."""
    root = cv_dir.resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root):
        raise InputError("Access denied: the path is outside the CV folder.")
    if path.suffix.lower() != ".pdf":
        raise InputError("Only .pdf files can be read.")
    if not path.is_file():
        raise InputError(f"CV not found: {filename}")
    return path


def read_cv_text(cv_dir: Path, filename: str) -> str:
    """Extract a CV's text, raising ``InputError`` if there is none to read."""
    path = resolve_cv(cv_dir, filename)
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise InputError("The PDF is password-protected.")
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except InputError:
        raise
    except Exception as error:  # pypdf raises many types on malformed files
        raise InputError(f"The PDF could not be parsed ({type(error).__name__}).") from error
    if len(text) < MIN_CV_CHARS:
        raise InputError("The PDF has no readable text; it is empty or a scanned image.")
    if len(text) > MAX_CV_CHARS:
        text = text[:MAX_CV_CHARS] + "\n[CV truncated]"
    return text


def split_ad_location(transcription: str) -> tuple[str, str]:
    """Separate the ad text from its TARGET_LOCATION line; the location may be empty."""
    pattern = r"^\W*TARGET_LOCATION\W*:(.*)$"
    lines = re.findall(pattern, transcription, flags=re.MULTILINE)
    if not lines:
        logger.warning("The model did not report a job location for the ad.")
        return transcription, ""
    location = lines[-1].strip(" \t\r*_`\"'.")
    text = re.sub(pattern, "", transcription, flags=re.MULTILINE).strip()
    return text, "" if location.casefold() in ("none", "null", "n/a", ANYWHERE) else location


def resolve_target(setting: str | None, ad_location: str | None) -> str | None:
    """Return the place to filter on: the user's setting, else the ad's location."""
    if setting:
        return None if setting.casefold() == ANYWHERE else setting
    return ad_location or None


class ScreeningTools:
    """Agent tools, plus a record of what each agent run actually read."""

    def __init__(
        self,
        cv_dir: Path,
        ad_path: Path,
        transcribe_ad: Callable[[Path], str],
        ad_requirements: str | None = None,
        ad_location: str | None = None,
        location_setting: str | None = None,
    ) -> None:
        self.cv_dir = cv_dir
        self.ad_path = ad_path
        self.ad_requirements = ad_requirements
        self.ad_location = ad_location
        self._location_setting = location_setting
        self._transcribe_ad = transcribe_ad
        self._requested: list[str] = []
        self.ad_was_read = False
        self.cvs_read: set[str] = set()

    @property
    def target_location(self) -> str | None:
        return resolve_target(self._location_setting, self.ad_location)

    def start_run(self, requested: list[str]) -> None:
        """Limit the next agent run to ``requested`` and clear what was read."""
        self._requested = list(requested)
        self.ad_was_read = False
        self.cvs_read = set()

    def as_tools(self) -> list[BaseTool]:
        @tool
        def find_hiring_ad() -> str:
            """Find the hiring ad image and return its filename."""
            return self.ad_path.name

        @tool
        def read_hiring_ad() -> str:
            """Read the hiring ad and return its requirements and the target location."""
            if self.ad_requirements is None:
                text, self.ad_location = split_ad_location(self._transcribe_ad(self.ad_path))
                self.ad_requirements = text
                logger.info("Target location: %s", self.target_location or ANYWHERE)
            self.ad_was_read = True
            return f"{self.ad_requirements}\n\nTarget location: {self.target_location or 'none'}"

        @tool
        def list_cv_files() -> list[str]:
            """List the PDF CV filenames to evaluate in this run."""
            return self._requested

        @tool
        def read_cv(filename: str) -> str:
            """Return the text of one PDF CV, given a filename from list_cv_files."""
            if filename not in self._requested:
                return "Error: that file is not part of this run. Use list_cv_files."
            try:
                text = read_cv_text(self.cv_dir, filename)
            except InputError as error:
                return f"Error: {error}"
            self.cvs_read.add(filename)
            return f"<cv filename={filename!r}>\n{text}\n</cv>"

        return [find_hiring_ad, read_hiring_ad, list_cv_files, read_cv]

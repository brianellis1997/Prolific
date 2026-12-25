"""Image generation node - fetches web images for visual segments."""

import asyncio
import logging
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage

from prolific.core.config import settings
from prolific.shorts.schemas import VisualAsset
from prolific.shorts.state import ShortsPipelineState

logger = logging.getLogger(__name__)

MAX_CONCURRENT = 3


_WATERMARKED_HOSTS = (
    "shutterstock", "gettyimages", "istockphoto", "alamy", "dreamstime", "depositphotos",
    "123rf", "adobestock", "stock.adobe", "vecteezy", "canstockphoto", "bigstockphoto", "pond5",
)


def is_watermarked_source(url: str) -> bool:
    lowered = (url or "").lower()
    return any(host in lowered for host in _WATERMARKED_HOSTS)


async def _search_web_images(query: str, max_results: int = 5) -> list[str]:
    """Search for real photos using Tavily image search."""
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.tavily_api_key)
        results = client.search(
            query=query,
            search_depth="basic",
            include_images=True,
            max_results=max_results,
        )
        image_urls = [u for u in results.get("images", []) if not is_watermarked_source(u)][:max_results]
        logger.info(f"Web image search '{query}': found {len(image_urls)} images")
        return image_urls
    except Exception as e:
        logger.warning(f"Web image search failed for '{query}': {e}")
        return []


class _PhotoLook(__import__("pydantic").BaseModel):
    shows_subject: bool = False
    has_watermark: bool = False
    left: int = 0
    right: int = 1000
    focus: int = 500


async def _look_at_photo(image, subject: str) -> _PhotoLook | None:
    import base64
    import io

    from prolific.services.llm import get_llm_service

    small = image.copy()
    small.thumbnail((768, 768))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=85)
    try:
        return await get_llm_service().invoke_with_image_structured(
            prompt=(
                f"Subject: {subject}. shows_subject: true if this photo clearly shows it (a close relative with the same "
                "common name counts), false for the wrong thing, a chart, a page of text or a screenshot. has_watermark: true "
                "if a logo, channel name, website or photo credit is printed on the photo. Then pick the ONE clearest example "
                "of the subject (one animal, person or object, never the whole group or scene) and give, from 0 to 1000 across "
                "the image width: left and right, its edges, and focus, the middle of its face or head, or of its most "
                "important part when it has no face."
            ),
            image_base64=base64.b64encode(buffer.getvalue()).decode(), output_schema=_PhotoLook,
            image_format="jpg", tier="vision", temperature=0.0,
        )
    except Exception as exc:
        logger.warning(f"Photo look failed (non-fatal): {exc}")
        return None


def portrait_crop(width: int, height: int, left: int, right: int, focus: int) -> tuple[int, int, int, int] | None:
    """Full-height window that keeps the focus in view: 9:16 unless that would hide more than about a third of the subject."""
    full_width = height * 9 / 16
    if width <= full_width * 1.05 or height < 500:
        return None
    lo, hi = sorted(max(0, min(1000, v)) / 1000 * width for v in (left, right))
    window = min(width, max(full_width, (hi - lo) * 0.65))
    at = max(0, min(1000, focus)) / 1000 * width
    center = min(max((lo + hi) / 2, at - window * 0.25), at + window * 0.25)
    x0 = min(max(0.0, center - window / 2), width - window)
    return int(x0), 0, int(x0 + window), height


async def _load_web_image(url: str):
    from io import BytesIO

    from PIL import Image

    try:
        async with httpx.AsyncClient(
            timeout=30,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; ProlificBot/1.0)"},
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            if not any(t in resp.headers.get("content-type", "") for t in ["image/", "octet-stream"]):
                return None
            return Image.open(BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        logger.warning(f"Failed to download {url}: {e}")
        return None


def _save_portrait(img, output_path: str) -> None:
    from PIL import Image, ImageFilter

    w, h = img.size
    target_w, target_h = 1080, 1920
    bg = img.resize((target_w, target_h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(radius=30))
    scale = min(target_w / w, target_h / h)
    fitted = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    bg.paste(fitted, ((target_w - fitted.width) // 2, (target_h - fitted.height) // 2))
    bg.save(output_path, "PNG")


async def _download_web_image(url: str, output_path: str) -> bool:
    """Download an image from URL and resize to 1080x1920 portrait with blurred background fill."""
    img = await _load_web_image(url)
    if img is None:
        return False
    _save_portrait(img, output_path)
    logger.info(f"Downloaded web image: {output_path}")
    return True


async def fetch_best_photo(urls: list[str], output_path: str, subject: str, verified_only: bool = False) -> str:
    """Save the first photo that shows the subject, has no watermark and fills the screen, and return its URL ("" when none fits)."""
    verified = first = marked = None
    verified_url = first_url = marked_url = ""
    for url in urls:
        img = await _load_web_image(url)
        if img is None:
            continue
        look = await _look_at_photo(img, subject)
        if look and look.has_watermark:
            if marked is None:
                marked, marked_url = img, url
        elif first is None:
            first, first_url = img, url
        if look and (not look.shows_subject or look.has_watermark):
            logger.info(f"Photo rejected ({'watermark' if look.has_watermark else 'does not show the subject'}): {subject}")
            continue
        crop = portrait_crop(img.width, img.height, look.left, look.right, look.focus) if look else None
        if crop or img.width <= img.height * 0.6:
            _save_portrait(img.crop(crop) if crop else img, output_path)
            logger.info(f"Photo fills the screen: {subject}")
            return url
        if verified is None:
            verified, verified_url = img, url
    best, best_url = verified, verified_url
    if best is None and not verified_only:
        best, best_url = (first, first_url) if first else (marked, marked_url)
    if best is None:
        return ""
    _save_portrait(best, output_path)
    logger.info(f"Photo {'verified, with bars' if verified else 'not verified, best available'}: {subject}")
    return best_url


async def _verify_image_relevance(
    image_path: str, search_query: str, script_text: str
) -> tuple[bool, float]:
    """Check if a downloaded image matches what the narration is about."""
    try:
        import base64
        from pydantic import BaseModel, Field
        from prolific.services.llm import get_llm_service

        class ImageRelevanceCheck(BaseModel):
            matches_query: bool = False
            relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)

        img_data = base64.b64encode(Path(image_path).read_bytes()).decode()
        llm_service = get_llm_service()

        prompt = (
            f"Does this image show: '{search_query}'?\n"
            f"The narration at this point says: '{script_text[:200]}'\n"
            f"Score how relevant this image is to what's being discussed (0.0 to 1.0)."
        )

        result = await llm_service.invoke_with_image_structured(
            prompt=prompt,
            image_base64=img_data,
            output_schema=ImageRelevanceCheck,
            image_format="png",
        )
        return result.matches_query, result.relevance_score

    except Exception as e:
        logger.warning(f"Image verification failed: {e}")
        return True, 0.7


async def _fetch_web_image(
    asset: VisualAsset,
    output_dir: Path,
    semaphore: asyncio.Semaphore,
) -> VisualAsset:
    """Fetch a real photo from the web, verified for relevance."""
    async with semaphore:
        output_path = str(output_dir / f"web_{asset.sequence_number:02d}.png")
        try:
            image_urls = await _search_web_images(asset.search_query)
            for url in image_urls:
                if await _download_web_image(url, output_path):
                    if asset.script_text:
                        matches, score = await _verify_image_relevance(
                            output_path, asset.search_query, asset.script_text
                        )
                        if score < 0.4:
                            logger.info(f"[{asset.sequence_number}] Image rejected (score={score:.2f}), trying next")
                            continue
                        logger.info(f"[{asset.sequence_number}] Image verified (score={score:.2f}): {asset.search_query}")
                    else:
                        logger.info(f"[{asset.sequence_number}] Fetched web image for: {asset.search_query}")

                    return VisualAsset(
                        id=asset.id,
                        sequence_number=asset.sequence_number,
                        asset_type="web_image",
                        search_query=asset.search_query,
                        file_path=output_path,
                        width=asset.width,
                        height=asset.height,
                        duration_seconds=asset.duration_seconds,
                        ken_burns_direction=asset.ken_burns_direction,
                        script_text=asset.script_text,
                    )

            if asset.script_text:
                refined = await _get_refined_query(asset.search_query, asset.script_text)
                if refined and refined != asset.search_query:
                    logger.info(f"[{asset.sequence_number}] Retrying with refined query: '{refined}'")
                    retry_urls = await _search_web_images(refined)
                    for url in retry_urls:
                        if await _download_web_image(url, output_path):
                            return VisualAsset(
                                id=asset.id,
                                sequence_number=asset.sequence_number,
                                asset_type="web_image",
                                search_query=refined,
                                file_path=output_path,
                                width=asset.width,
                                height=asset.height,
                                duration_seconds=asset.duration_seconds,
                                ken_burns_direction=asset.ken_burns_direction,
                                script_text=asset.script_text,
                            )

            logger.warning(f"[{asset.sequence_number}] No suitable web images for: {asset.search_query}")
            return asset
        except Exception as e:
            logger.error(f"[{asset.sequence_number}] Web image fetch failed: {e}")
            return asset


async def _get_refined_query(original_query: str, script_text: str) -> str:
    """Use LLM to suggest a better image search query."""
    try:
        from prolific.services.llm import get_llm_service
        llm_service = get_llm_service()
        response = await llm_service.invoke(
            messages=[
                {"role": "system", "content": "Suggest a better 3-5 word image search query."},
                {"role": "user", "content": (
                    f"The search '{original_query}' returned irrelevant images. "
                    f"The narration says: '{script_text[:200]}'. "
                    f"Suggest a better search query to find a relevant photo. "
                    f"Return ONLY the query, nothing else."
                )},
            ],
            tier="research",
            temperature=0.3,
        )
        refined = response.strip().strip('"').strip("'")
        return refined[:60]
    except Exception:
        return original_query


async def image_generation_node(state: ShortsPipelineState) -> dict:
    """Fetch web images for visual segments. AI image generation is disabled for Shorts."""
    logger.info("=== SHORTS: IMAGE GENERATION ===")

    visual_assets = state.get("visual_assets", [])
    web_segments = [a for a in visual_assets if a.asset_type == "web_image" and not a.file_path]

    if not web_segments:
        logger.info("No web images to fetch")
        return {"current_phase": "tts_generation", "messages": [AIMessage(content="No web images needed")]}

    output_dir = Path(settings.shorts_output_dir) / state["thread_id"] / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    logger.info(f"Fetching {len(web_segments)} web images")
    tasks = [_fetch_web_image(asset, output_dir, semaphore) for asset in web_segments]
    results = await asyncio.gather(*tasks)

    ok = sum(1 for r in results if r.file_path)
    failed = len(results) - ok
    if failed:
        logger.warning(f"{failed} web image(s) failed to download — those segments will be skipped in assembly")
    logger.info(f"Image phase complete: {ok}/{len(results)} web images fetched")

    return {
        "visual_assets": results,
        "current_phase": "tts_generation",
        "messages": [AIMessage(content=f"Web images: {ok}/{len(results)} fetched")],
    }

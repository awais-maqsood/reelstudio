"""Finished films and the clips of their shots go to the Huawei OBS bucket (S3-compatible API) and are played through the CDN in front of it.

Settings live in obs.env next to this file (see obs.env.example); keep that file private (chmod 600).
Without obs.env, or without boto3, the studio plays the local file as before.

While the CDN does not serve a film (it refused .mp4 files when this was written), the film is played from the bucket
itself through a signed link; the studio keeps asking the CDN and changes over when it answers.

Every build of a film, and every try of a clip, gets its own name in the bucket (final_<time it was made>.mp4,
shots/03/clip_<time it was made>.mp4), so the CDN never serves an old one: a name, once uploaded, never changes.
"""
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = Path(os.environ.get("STUDIO_OBS_ENV", HERE / "obs.env"))
DEFAULT_CDN = "https://media.zongmobiletv.com"
LINK_SECONDS = 6 * 3600
NEEDED = ("OBS_ACCESS_KEY_ID", "OBS_SECRET_ACCESS_KEY", "OBS_ENDPOINT", "OBS_BUCKET")
_cfg, _client = None, None


def config() -> dict:
    global _cfg
    if _cfg is None:
        lines = ENV.read_text(encoding="utf-8").splitlines() if ENV.exists() else []
        _cfg = {k.strip(): v.strip().strip('"').strip("'")
                for k, v in (l.split("=", 1) for l in lines if "=" in l and not l.lstrip().startswith("#"))}
    return _cfg


def enabled() -> bool:
    if not all(config().get(k) for k in NEEDED):
        return False
    try:
        import boto3  # noqa: F401
    except ImportError:
        return False
    return True


def client():
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config
        c = config()
        _client = boto3.client(
            "s3", endpoint_url=c["OBS_ENDPOINT"], region_name=c.get("OBS_REGION") or None,
            aws_access_key_id=c["OBS_ACCESS_KEY_ID"], aws_secret_access_key=c["OBS_SECRET_ACCESS_KEY"],
            # OBS wants bucket-in-hostname addressing and no optional checksum headers
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}, retries={"max_attempts": 4},
                          request_checksum_calculation="when_required", response_checksum_validation="when_required"))
    return _client


def key_for(film: str, rel: str, version: int) -> str:
    """rel is the file's path inside the film folder: final.mp4, shots/03/clip.mp4, shots/03/final.mp4."""
    stem, ext = os.path.splitext(rel)
    return f"{config().get('OBS_PREFIX', 'vimax-studio/films').strip('/')}/{film}/{stem}_{version}{ext}"


def url_for(key: str) -> str:
    return f"{(config().get('CDN_URL') or DEFAULT_CDN).rstrip('/')}/{key}"


def upload(path: Path, key: str) -> int:
    """Upload one film; returns its size after checking the bucket copy is as large as the local file."""
    bucket = config()["OBS_BUCKET"]
    client().upload_file(str(path), bucket, key, ExtraArgs={"ContentType": "video/mp4",
                                                            "CacheControl": "public, max-age=31536000, immutable"})
    size = client().head_object(Bucket=bucket, Key=key)["ContentLength"]
    if size != Path(path).stat().st_size:
        raise RuntimeError(f"bucket copy is {size} bytes, local file is {Path(path).stat().st_size}")
    return size


def check_cdn(key: str, size: int) -> str:
    """The film's CDN address, after checking that the CDN really serves the whole file to a browser."""
    url = url_for(key)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0 (ViMax Studio)"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            served = int(r.headers.get("Content-Length") or -1)
    except Exception as exc:
        raise RuntimeError(f"uploaded, but the CDN does not serve it ({getattr(exc, 'code', type(exc).__name__)}): {url}")
    if served != size:
        raise RuntimeError(f"uploaded, but the CDN serves {served} bytes instead of {size}: {url}")
    return url


def link(key: str) -> str:
    """A signed link straight to the bucket, valid for LINK_SECONDS: used while the CDN does not serve the film."""
    params = {"Bucket": config()["OBS_BUCKET"], "Key": key, "ResponseContentType": "video/mp4"}
    return client().generate_presigned_url("get_object", Params=params, ExpiresIn=LINK_SECONDS)


def delete(key: str):
    client().delete_object(Bucket=config()["OBS_BUCKET"], Key=key)

import argparse
import os
import sys

import yt_dlp

COOKIES_PATH = "scripts/cookies.txt"
COOKIES_HELP = (
    f"Error: YouTube cookies file not found at {COOKIES_PATH}.\n"
    "YouTube often blocks downloads without a signed-in session. Export your browser's\n"
    "youtube.com cookies in Netscape format (e.g. with a 'Get cookies.txt' browser extension,\n"
    "or `yt-dlp --cookies-from-browser chrome --cookies scripts/cookies.txt`) and save them\n"
    f"to {COOKIES_PATH}. This file is gitignored; never commit it."
)


def require_cookies():
    if not os.path.exists(COOKIES_PATH):
        print(COOKIES_HELP, file=sys.stderr)
        sys.exit(1)


def download_video(url, output_path="data/raw_footage/", resolutions=["1080"], name=None):
    require_cookies()
    for res in resolutions:
        filename = f"{name}_{res}p.%(ext)s" if name else f"%(title)s_{res}p.%(ext)s"
        ydl_opts = {
            "format": f"bestvideo[height<={res}][ext=mp4][vcodec^=avc]+bestaudio[ext=m4a]/bestvideo[height<={res}][ext=mp4]+bestaudio[ext=m4a]/best[height<={res}][ext=mp4]/best",
            "outtmpl": f"{output_path}{filename}",
            "cookiefile": COOKIES_PATH,
            "quiet": False,
            # YouTube often drops long single requests mid-stream: download in
            # 10 MB chunks, retry dropped ones, and resume partial files.
            "http_chunk_size": 10 * 1024 * 1024,
            "retries": 10,
            "fragment_retries": 10,
            "continuedl": True,
        }

        try:
            print(f"Downloading {url} in {res}p...")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as e:
            print(f"Error downloading {url} in {res}p: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download YouTube videos for FYP raw footage."
    )
    parser.add_argument(
        "urls",
        metavar="URL",
        type=str,
        nargs="+",
        help="one or more YouTube video URLs",
    )
    parser.add_argument(
        "--path",
        type=str,
        default="data/raw_footage/",
        help="output directory path (default: data/raw_footage/)",
    )
    parser.add_argument(
        "--res",
        type=str,
        nargs="+",
        default=["1080"],
        help="the resolution(s) of the video(s) to download (e.g., 1080 720)",
    )
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        default=None,
        help="custom filename stem for the downloaded video (only valid with a single URL)",
    )

    args = parser.parse_args()

    if args.name and len(args.urls) > 1:
        parser.error("-n/--name can only be used when downloading a single video")

    for url in args.urls:
        download_video(url, args.path, args.res, args.name)

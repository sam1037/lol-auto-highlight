import argparse

import yt_dlp


def download_video(url, output_path="data/raw_footage/", resolutions=["1080"], name=None):
    for res in resolutions:
        filename = f"{name}_{res}p.%(ext)s" if name else f"%(title)s_{res}p.%(ext)s"
        ydl_opts = {
            "format": f"bestvideo[height<={res}][ext=mp4][vcodec^=avc]+bestaudio[ext=m4a]/bestvideo[height<={res}][ext=mp4]+bestaudio[ext=m4a]/best[height<={res}][ext=mp4]/best",
            "outtmpl": f"{output_path}{filename}",
            "cookiefile": "scripts/cookies.txt",
            "quiet": False,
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

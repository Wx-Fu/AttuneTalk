"""Package the qualitative gallery with metadata-free, fast-start MP4 assets."""

import argparse
import json
import subprocess
from pathlib import Path

METHODS = [
    dict(id="attunetalk_hunyuan", name="AttuneTalk · HunyuanVideo-Avatar", ours=True),
    dict(id="attunetalk_multi", name="AttuneTalk · MultiTalk", ours=True),
    dict(id="hunyuanvideo", name="HunyuanVideo-Avatar", ours=False),
    dict(id="multitalk", name="MultiTalk", ours=False),
    dict(id="playmate2", name="PlayMate2", ours=False),
    dict(id="infinitetalk", name="InfiniteTalk", ours=False),
    dict(id="interacthuman", name="InteractHuman", ours=False),
]
ORDER = [
    "6cf49558640ba896c942a73851b2b012",
    "4ffb504b054e340f8c817a628be10025",
    "75bb19cc9970f8bcd2f612b93fab42f9",
    "259404f8b9807c0198a0743696fa834a",
    "3799006d3344fa558cd4a327c0134089",
    "bf68ea66658f13189d2a588b7e670e58",
    "288b449eafd0b6d07f59c6837bc51740",
    "a963de332199bb00a0faaa310c65b4f3",
]


def run(ffmpeg, arguments):
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *arguments],
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError("FFmpeg failed while preparing a demo asset")


def package(source, output, ffmpeg):
    source, output = Path(source), Path(output)
    samples = []
    for index, sample_id in enumerate(ORDER):
        directory = source / sample_id
        files = ["gt", *[m["id"] for m in METHODS]]
        if not all((directory / f"{name}.mp4").is_file() for name in files):
            raise ValueError(f"Incomplete comparison group: {sample_id}")
        destination = output / "media" / sample_id
        destination.mkdir(parents=True, exist_ok=True)
        videos = {}
        for name in files:
            run(
                ffmpeg,
                [
                    "-i",
                    str(directory / f"{name}.mp4"),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(destination / f"{name}.mp4"),
                ],
            )
            videos[name] = f"media/{sample_id}/{name}.mp4"
        run(
            ffmpeg,
            [
                "-i",
                str(directory / "gt.mp4"),
                "-frames:v",
                "1",
                "-vf",
                "scale=480:-2",
                "-q:v",
                "3",
                "-map_metadata",
                "-1",
                "-update",
                "1",
                str(destination / "poster.jpg"),
            ],
        )
        samples.append(
            dict(
                id=f"sample-{index + 1:02d}",
                label=f"Conversation {index + 1:02d}",
                poster=f"media/{sample_id}/poster.jpg",
                videos=videos,
            )
        )
        print(f"Prepared conversation {index + 1:02d}: {len(videos)} videos")
    (output / "data.json").write_text(
        json.dumps(
            dict(methods=METHODS, samples=samples), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("demo"))
    parser.add_argument("--ffmpeg", default="")
    args = parser.parse_args()
    ffmpeg = args.ffmpeg
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    package(args.source, args.output, ffmpeg)


if __name__ == "__main__":
    main()

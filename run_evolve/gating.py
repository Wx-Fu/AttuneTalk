"""Frame-level proposal gates from window-level speaker ownership."""


def schedule_frame_gates(schedule, num_frames, num_speakers):
    votes = [[0] * num_speakers for _ in range(num_frames)]
    blocked = [False] * num_frames
    overlap = [False] * num_frames
    covered = [False] * num_frames
    for item in schedule.get("ownership", []):
        window = schedule["windows"][int(item["window_idx"])]
        owner = item.get("owner_idx")
        own = item.get("type") == "own" and owner is not None
        for frame in range(
            max(0, int(window["start_frame"])),
            min(num_frames, int(window["end_frame"])),
        ):
            covered[frame] = True
            if own and 0 <= int(owner) < num_speakers:
                votes[frame][int(owner)] += 1
            else:
                blocked[frame] = True
            overlap[frame] |= item.get("type") == "overlap"
    active = [[False] * num_frames for _ in range(num_speakers)]
    owners = [-1] * num_frames
    for frame, counts in enumerate(votes):
        maximum = max(counts, default=0)
        if not blocked[frame] and maximum > 0 and counts.count(maximum) == 1:
            owner = counts.index(maximum)
            active[owner][frame] = True
            owners[frame] = owner
    allowed = [seen and not ov for seen, ov in zip(covered, overlap)]
    return active, owners, allowed


def latent_gate(values, frames, device, dtype, *, offset=0, batched=False):
    import torch

    values = [] if values is None else values
    compressed = []
    for index in range(frames):
        start = int(offset + index * 4)
        end = min(len(values), start + 4)
        # Never blend an excluded frame into a nonzero targeted latent edit.
        compressed.append(float(start < end and all(values[start:end])))
    gate = torch.tensor(compressed, device=device, dtype=dtype)[None, :, None, None]
    return gate[None] if batched else gate

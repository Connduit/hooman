"""Demonstrate contextual recall, ambiguity, and learning a new location."""

from models.associative import AssociativeMemory


def present(memory: AssociativeMemory, room: str | None, item: str) -> None:
    memory.reset_cues()
    if room is not None:
        memory.observe("room", room, 0)
    memory.observe("object", item, 10)


def teach(memory: AssociativeMemory, room: str, item: str, location: str) -> None:
    present(memory, room, item)
    memory.learn(location, 20)


def query(
    memory: AssociativeMemory, room: str | None, item: str, time_ms: int = 65
) -> str | None:
    present(memory, room, item)
    memory.observe("distractor", "door closes", 25)
    return memory.recall(time_ms).location


def main() -> None:
    memory = AssociativeMemory()
    teach(memory, "kitchen", "mug", "left shelf")
    teach(memory, "office", "mug", "cabinet")

    for room in ("kitchen", "office"):
        print(f"{room} mug: {query(memory, room, 'mug')}")
    print(f"Mug without room: {query(memory, None, 'mug') or 'ambiguous'}")
    print(f"Kitchen mug after 250 ms: {query(memory, 'kitchen', 'mug', 250) or 'no recall'}")

    exposures = 0
    for exposures in range(1, 6):
        teach(memory, "kitchen", "mug", "dish rack")
        if query(memory, "kitchen", "mug") == "dish rack":
            break
    print(f"Kitchen mug after {exposures} update(s): {query(memory, 'kitchen', 'mug')}")
    print(f"Office mug after kitchen update: {query(memory, 'office', 'mug')}")


if __name__ == "__main__":
    main()

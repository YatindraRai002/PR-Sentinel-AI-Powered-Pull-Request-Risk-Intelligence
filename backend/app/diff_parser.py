from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ChangedLine:
    number: int | None
    text: str
    change: str
    signals: list[str] = field(default_factory=list)


@dataclass
class ChangedFile:
    path: str
    added: list[ChangedLine] = field(default_factory=list)
    removed: list[ChangedLine] = field(default_factory=list)
    context: list[str] = field(default_factory=list)

    @property
    def added_code(self) -> str:
        return "\n".join(line.text for line in self.added)


def parse_unified_diff(diff: str) -> list[ChangedFile]:
    files: list[ChangedFile] = []
    current: ChangedFile | None = None
    old_line = 0
    new_line = 0

    for line in diff.splitlines():
        if line.startswith("diff --git "):
            match = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
            path = match.group(2) if match else line.removeprefix("diff --git ")
            current = ChangedFile(path=path)
            files.append(current)
            continue
        if current is None:
            continue
        if line.startswith("@@ "):
            match = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if match:
                old_line, new_line = int(match.group(1)), int(match.group(2))
            continue
        if line.startswith(("---", "+++", "\\ No newline")):
            continue
        if line.startswith("+"):
            current.added.append(ChangedLine(new_line, line[1:], "added"))
            new_line += 1
        elif line.startswith("-"):
            current.removed.append(ChangedLine(old_line, line[1:], "removed"))
            old_line += 1
        elif line.startswith(" "):
            current.context.append(line[1:])
            old_line += 1
            new_line += 1

    return [file for file in files if file.added or file.removed]

from __future__ import annotations

from grox.data_loaders.data_types import User


class UserRenderer:
    @staticmethod
    def render(user: User | None) -> list[str]:
        if user is None:
            return ["User: unknown"]

        fields = [f"User ID: {user.id}"]
        if user.handle:
            fields.append(f"Handle: @{user.handle}")
        if user.name:
            fields.append(f"Name: {user.name}")
        if user.follower_count is not None:
            fields.append(f"Followers: {user.follower_count}")
        if user.is_verified:
            fields.append("Verified: true")
        if user.is_protected:
            fields.append("Protected: true")
        return ["\n".join(fields)]

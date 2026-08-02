from __future__ import annotations

from grox.data_loaders.data_types import Post
from grox.lm.convo import Message, Role
from grox.lm.post import PostRenderer


class ThreadRenderer:
    @staticmethod
    def render(
        post: Post,
        role: Role = Role.USER,
        separator: str = "\n",
        include_signals: bool = False,
    ) -> Message:
        content = []
        if post.ancestors:
            for ancestor in post.ancestors:
                content.extend(PostRenderer.render(ancestor))
        content.extend(PostRenderer.render(post))
        if include_signals and post.user:
            content.append(f"Author followers: {post.user.follower_count or 0}")
        return Message(role=role, content=content, separator=separator)

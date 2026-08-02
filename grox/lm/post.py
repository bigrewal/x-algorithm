from __future__ import annotations

from grox.data_loaders.data_types import Post


class PostRenderer:
    @staticmethod
    def render(post: Post, include_reply_to: bool = False) -> list[str]:
        content = [f"Post ID: {post.id}\nText: {post.text}"]
        if include_reply_to and post.ancestors:
            content.append(
                "Reply context:\n"
                + "\n".join(
                    f"- {ancestor.id}: {ancestor.text}"
                    for ancestor in post.ancestors
                )
            )
        if post.quoted_post:
            content.append(
                f"Quoted post {post.quoted_post.id}: {post.quoted_post.text}"
            )
        return content


class LitePostRenderer:
    @staticmethod
    def render_for_embedding(post: Post) -> list[str]:
        return [post.text]


class EvalPostRenderer:
    @staticmethod
    def render_for_embedding(post: Post) -> list[str]:
        return PostRenderer.render(post, include_reply_to=True)

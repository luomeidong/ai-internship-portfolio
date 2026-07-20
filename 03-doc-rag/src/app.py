"""Gradio UI for doc RAG."""

from __future__ import annotations

import gradio as gr

from query import answer_with_context, retrieve


def ask(question: str):
    question = (question or "").strip()
    if not question:
        return "请输入问题。", ""
    hits = retrieve(question)
    answer = answer_with_context(question, hits)
    refs = "\n\n".join(
        f"- {h['id']} (score={h['score']:.3f})\n  {h['text'][:220]}" for h in hits
    )
    return answer, refs


demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(lines=2, label="问题", placeholder="例如：暑期实习一般多久？"),
    outputs=[gr.Textbox(lines=10, label="回答"), gr.Textbox(lines=14, label="引用")],
    title="AI 实习知识库 RAG Demo",
    description="本地文档检索增强问答（回答带 chunk 引用）。",
    examples=[
        ["暑期实习一般多久？"],
        ["什么是 RAG？"],
        ["类别不平衡可以怎么处理？"],
        ["EfficientNet-B0 常用于什么？"],
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861, share=False)

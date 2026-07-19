"""Simple Gradio UI for doc RAG."""

import gradio as gr

from query import answer_with_context, retrieve


def ask(question: str):
    hits = retrieve(question)
    answer = answer_with_context(question, hits)
    refs = "\n\n".join(f"- {h['id']} (score={h['score']:.3f}): {h['text'][:200]}" for h in hits)
    return answer, refs


demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(lines=2, label="问题"),
    outputs=[gr.Textbox(lines=8, label="回答"), gr.Textbox(lines=12, label="引用")],
    title="Doc RAG Demo",
)

if __name__ == "__main__":
    demo.launch()

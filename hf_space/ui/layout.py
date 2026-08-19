import gradio as gr
from ui.styles import CSS
from ui.handlers import (
    on_simplify, on_search_symbols, on_generate_icons,
    on_generate_audio, on_export_docx, on_export_markdown,
    on_export_audio_zip, on_reset,
)


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="EasyRead — Document Simplification") as demo:

        # Session state — one dict per browser tab, invisible to the user
        session = gr.State({})

        gr.Markdown("# EasyRead Document Simplification\nConvert complex documents into Easy Read format with pictogram icons.")

        error_box   = gr.Markdown(visible=False, elem_classes=["error-box"])
        loading_box = gr.Markdown(visible=False)

        # ── Step 1: Input ────────────────────────────────────────────────────
        with gr.Group():
            gr.Markdown("### Step 1: Enter Your Text")
            text_input = gr.Textbox(label="Text to Simplify", lines=8, placeholder="Paste the document text here…")
            with gr.Row():
                context_input = gr.Textbox(label="Context (optional)", lines=2, scale=1)
                terms_input   = gr.Textbox(label="Terms to Preserve (optional)", lines=2, scale=1)
            with gr.Row():
                lang_dd      = gr.Dropdown(["None", "Swahili", "French", "Spanish", "German"], value="None", label="Translate to", scale=1)
                simplify_btn = gr.Button("Simplify Text", variant="primary", size="lg", scale=2)
                reset_btn    = gr.Button("Reset", variant="secondary", scale=1)

        # ── Step 2: Review ───────────────────────────────────────────────────
        with gr.Group(visible=False, elem_classes=["section-box"]) as review_section:
            gr.Markdown("### Step 2: Review & Approve Sentences")
            with gr.Accordion("Validation Feedback", open=False):
                validation_display = gr.Markdown()
            sentences_table = gr.Dataframe(
                headers=["#", "Sentence", "Image Prompt", "Highlighted", "Translation"],
                datatype=["number", "str", "str", "bool", "str"],
                column_count=(5, "fixed"),
                interactive=True, wrap=True,
            )
            symbols_btn = gr.Button("Search Global Symbols", variant="primary", size="lg")

        # ── Step 3: Symbols ──────────────────────────────────────────────────
        with gr.Group(visible=False, elem_classes=["section-box"]) as symbols_section:
            gr.Markdown("### Step 3: Symbol Search Results")
            symbol_results_html = gr.HTML()
            gr.Markdown("Edit the **AI Prompt** column for sentences without a symbol match, then click **Generate AI Images**.")
            ai_prompts_table = gr.Dataframe(
                headers=["#", "Sentence", "AI Prompt"],
                datatype=["number", "str", "str"],
                column_count=(3, "fixed"),
                interactive=True, wrap=True,
            )
            generate_icons_btn = gr.Button("Generate AI Images", variant="primary", size="lg")

        # ── Step 4: Results ──────────────────────────────────────────────────
        with gr.Group(visible=False, elem_classes=["section-box"]) as results_section:
            gr.Markdown("### Step 4: Your Easy Read Document")
            results_html = gr.HTML()
            with gr.Row():
                export_docx_btn = gr.Button("Export to Word (.docx)", variant="secondary")
                export_md_btn   = gr.Button("Export to Markdown (.md)", variant="secondary")
            docx_file = gr.File(label="Word Document", visible=False)
            md_file   = gr.File(label="Markdown File",  visible=False)
            gr.Markdown("---")
            audio_btn     = gr.Button("Generate Audio", variant="primary")
            audio_display = gr.HTML(visible=False)
            audio_zip_btn = gr.Button("Export Audio (.zip)", variant="secondary", visible=False)
            audio_zip_file = gr.File(label="Audio ZIP", visible=False)

        # ── Event wiring ─────────────────────────────────────────────────────

        simplify_btn.click(
            fn=lambda: gr.update(visible=True, value="Simplifying… this may take a moment."),
            outputs=[loading_box],
        ).then(
            fn=on_simplify,
            inputs=[text_input, context_input, terms_input, lang_dd],
            outputs=[error_box, review_section, sentences_table, session, validation_display],
        ).then(fn=lambda: gr.update(visible=False), outputs=[loading_box])

        symbols_btn.click(
            fn=lambda: gr.update(visible=True, value="Searching symbols…"),
            outputs=[loading_box],
        ).then(
            fn=on_search_symbols,
            inputs=[sentences_table, session],
            outputs=[error_box, symbols_section, symbol_results_html, ai_prompts_table, session],
        ).then(fn=lambda: gr.update(visible=False), outputs=[loading_box])

        generate_icons_btn.click(
            fn=lambda: gr.update(visible=True, value="Generating AI images… this may take a moment."),
            outputs=[loading_box],
        ).then(
            fn=on_generate_icons,
            inputs=[ai_prompts_table, session],
            outputs=[error_box, results_section, results_html, session],
        ).then(fn=lambda: gr.update(visible=False), outputs=[loading_box])

        audio_btn.click(
            fn=lambda: gr.update(visible=True, value="Generating audio…"),
            outputs=[loading_box],
        ).then(
            fn=on_generate_audio,
            inputs=[session],
            outputs=[error_box, audio_display, session],
        ).then(
            fn=lambda: gr.update(visible=True),
            outputs=[audio_zip_btn],
        ).then(fn=lambda: gr.update(visible=False), outputs=[loading_box])

        export_docx_btn.click(fn=on_export_docx, inputs=[session], outputs=[docx_file]).then(
            fn=lambda: gr.update(visible=True), outputs=[docx_file]
        )
        export_md_btn.click(fn=on_export_markdown, inputs=[session], outputs=[md_file]).then(
            fn=lambda: gr.update(visible=True), outputs=[md_file]
        )
        audio_zip_btn.click(fn=on_export_audio_zip, inputs=[session], outputs=[audio_zip_file]).then(
            fn=lambda: gr.update(visible=True), outputs=[audio_zip_file]
        )

        reset_btn.click(
            fn=on_reset,
            outputs=[text_input, context_input, terms_input, lang_dd,
                     error_box, review_section, symbols_section, results_section,
                     sentences_table, session],
        )

    return demo

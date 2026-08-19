import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

from ui.layout import build_interface
from ui.styles import CSS

demo = build_interface()

if __name__ == "__main__":
    demo.launch(css=CSS, server_name="0.0.0.0", server_port=7860)

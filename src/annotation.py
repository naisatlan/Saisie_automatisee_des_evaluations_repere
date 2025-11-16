import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RectangleSelector
from PIL import Image
import numpy as np
import cv2
import json
from .scaling import detect_bottom_number, detect_gray_bar
from .import_export import import_pdf_pages
from .detection import find_box_qcm,find_box_text



def annotate_template_meta(model_jpg):
    bgr = cv2.imread(model_jpg)
    if bgr is None:
        raise FileNotFoundError(model_jpg)
    H, W = bgr.shape[:2]

    quad_bar = detect_gray_bar(bgr)
    xb, yb, wb, hb = cv2.boundingRect(quad_bar.astype(np.int32))

    quad_num = detect_bottom_number(bgr)
    xn, yn, wn, hn = cv2.boundingRect(quad_num.astype(np.int32))

    return {
        "template": {
            "size": {"width": int(W), "height": int(H)},
            "gray_bar": {"x": int(xb), "y": int(yb), "w": int(wb), "h": int(hb)},
            "bottom_number": {"x": int(xn), "y": int(yn), "w": int(wn), "h": int(hn)}
        }
    }


class AnnotatorGUI:
    def __init__(self, pdf_file, jpg_dir, layout_path):
        self.pages = import_pdf_pages(pdf_file, jpg_dir)
        self.layout_path = layout_path
        self.results = {"pages": []}
        self.current_page = 0

        self.mode = None
        self.annotations = []
        self.selector = None
        self.cid_click = None

        self.fig, self.ax = plt.subplots()
        self.fig.subplots_adjust(
            left=0.03,
            right=0.75,
            bottom=0.05,
            top=0.98,
        )

        ax_qcm  = plt.axes([0.78, 0.80, 0.20, 0.08])
        ax_text = plt.axes([0.78, 0.68, 0.20, 0.08])
        ax_undo = plt.axes([0.83, 0.54, 0.10, 0.06])
        ax_next = plt.axes([0.78, 0.05, 0.20, 0.08])


        self.btn_qcm = Button(ax_qcm, "QCM")
        self.btn_text = Button(ax_text, "Texte")
        self.btn_next = Button(ax_next, "Page suivante")
        self.btn_undo = Button(ax_undo, "Annuler")

        self.default_color_qcm = self.btn_qcm.ax.get_facecolor()
        self.default_color_text = self.btn_text.ax.get_facecolor()

        self.btn_qcm.on_clicked(self.set_mode_qcm)
        self.btn_text.on_clicked(self.set_mode_text)
        self.btn_next.on_clicked(self.next_page)
        self.btn_undo.on_clicked(self.undo_last)

        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.show_page()
        plt.show()


    def show_page(self):
        jpg_file = self.pages[self.current_page]
        self.jpg_file = jpg_file

        self.img_pil = Image.open(jpg_file).convert("RGB")
        self.img_cv = cv2.cvtColor(np.array(self.img_pil), cv2.COLOR_RGB2BGR)

        self.ax.clear()
        self.ax.imshow(self.img_pil)
        self.ax.set_title(
            f"Page {self.current_page+1}/{len(self.pages)} — "
            f"Choisissez un mode (QCM ou Texte)."
        )

        self.annotations = []
        self.activate_mode()
        self.fig.canvas.draw_idle()


    def set_mode_text(self, event=None):
        self.mode = "text"
        self.ax.set_title(
            f"Page {self.current_page+1}/{len(self.pages)} — "
            "Mode TEXTE : dessinez des rectangles sur les cases à texte."
        )
        self.activate_mode()

    def set_mode_qcm(self, event=None):
        self.mode = "qcm"
        self.ax.set_title(
            f"Page {self.current_page+1}/{len(self.pages)} — "
            "Mode QCM : cliquez sur chaque case (A→D, puis question suivante)."
        )
        self.activate_mode()

    def activate_mode(self):
        if self.selector is not None:
            self.selector.set_active(False)
            self.selector.disconnect_events()
            self.selector = None
        
        if self.cid_click is not None:
            self.fig.canvas.mpl_disconnect(self.cid_click)
            self.cid_click = None
        self.btn_qcm.ax.set_facecolor(self.default_color_qcm)
        self.btn_text.ax.set_facecolor(self.default_color_text)

        if self.mode == "text":
            self.btn_text.ax.set_facecolor("#888888")

            self.selector = RectangleSelector(
                self.ax, self.on_select_text,
                useblit=True,
                button=[1],
                minspanx=5, minspany=5,
                spancoords='pixels',
                interactive=True
            )

        elif self.mode == "qcm":
            self.btn_qcm.ax.set_facecolor("#888888")

            self.cid_click = self.fig.canvas.mpl_connect(
                "button_press_event", self.on_click_qcm
            )

        self.fig.canvas.draw_idle()


    def on_select_text(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return

        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)

        fx, fy, fw, fh = find_box_text(self.img_cv, x, y, w, h)
        self.annotations.append({
            "id": f"Box_{len(self.annotations)+1}",
            "x": fx, "y": fy, "w": fw, "h": fh,
            "type": "numeric_box"
        })

        rect = plt.Rectangle(
            (fx, fy), fw, fh,
            fill=False, edgecolor='red', linewidth=2
        )
        self.ax.add_patch(rect)
        self.fig.canvas.draw_idle()


    def on_click_qcm(self, event):
        if event.inaxes != self.ax:
            return

        cx, cy, _ = find_box_qcm(self.img_cv, event.xdata, event.ydata)
        q_index = len(self.annotations) // 4 + 1
        choice_index = len(self.annotations) % 4
        choice_letter = chr(65 + choice_index)
        self.annotations.append({
            "id": f"Q{q_index}_{choice_letter}",
            "cx": int(cx),
            "cy": int(cy),
            "type": "omr_center"
        })

        self.ax.plot(
            cx, cy, marker="+", color="red",
            markersize=10, markeredgewidth=2
        )
        self.fig.canvas.draw_idle()


    def on_scroll(self, event):
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        base_scale = 1.2
        if event.button == 'up':
            scale_factor = 1 / base_scale
        elif event.button == 'down':
            scale_factor = base_scale
        else:
            return

        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()
        xdata = event.xdata
        ydata = event.ydata

        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor

        relx = (cur_xlim[1] - xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[1] - ydata) / (cur_ylim[1] - cur_ylim[0])

        self.ax.set_xlim([xdata - new_width * (1 - relx),
                          xdata + new_width * relx])
        self.ax.set_ylim([ydata - new_height * (1 - rely),
                          ydata + new_height * rely])

        self.fig.canvas.draw_idle()


    def undo_last(self, event=None):
        if not self.annotations:
            return

        self.annotations.pop()
        self.ax.clear()
        self.ax.imshow(self.img_pil)

        if self.mode == "text":
            self.ax.set_title(
                f"Page {self.current_page+1}/{len(self.pages)} — "
                "Mode TEXTE : dessinez des rectangles sur les cases à texte."
            )
        elif self.mode == "qcm":
            self.ax.set_title(
                f"Page {self.current_page+1}/{len(self.pages)} — "
                "Mode QCM : cliquez sur chaque case (A→D, puis question suivante)."
            )
        else:
            self.ax.set_title(
                f"Page {self.current_page+1}/{len(self.pages)} — "
                "Choisissez un mode (QCM ou Texte)."
            )

        for ann in self.annotations:
            if ann["type"] == "numeric_box":
                rect = plt.Rectangle(
                    (ann["x"], ann["y"]), ann["w"], ann["h"],
                    fill=False, edgecolor='red', linewidth=2
                )
                self.ax.add_patch(rect)
            elif ann["type"] == "omr_center":
                self.ax.plot(
                    ann["cx"], ann["cy"],
                    marker="+", color="red",
                    markersize=10, markeredgewidth=2
                )

        self.fig.canvas.draw_idle()


    def on_key(self, event):
        if event.key in ("enter", "return"):
            self.next_page(None)
        elif event.key in ("backspace", "delete"):
            self.undo_last()

    def next_page(self, event):
        data = {
            "image": self.jpg_file,
            "index": self.current_page + 1,
            **(annotate_template_meta(self.jpg_file))
        }
        if self.mode == "text":
            data["boxes"] = self.annotations
        elif self.mode == "qcm":
            data["centers"] = self.annotations

        self.results["pages"].append(data)

        if self.current_page + 1 >= len(self.pages):
            self.finish()
        else:
            self.current_page += 1
            self.show_page()

    def finish(self):
        with open(self.layout_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"\n Layout multi-pages créé : {self.layout_path}")
        plt.close(self.fig)

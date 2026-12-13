"""Build the two layout models (`layout` feature, OCRBLAZE_LAYOUT_DIR) and check them against the pins below.
Not part of the image: the files are mounted at run time.

Usage: python -I layout_models.py OUT_DIR PB2_DIR

  layout.onnx  Docling Heron (docling-project/docling-layout-heron, Apache-2.0), an RT-DETR, exported to ONNX at a
               512 x 512 input (opset 17), then int8: static QDQ on Conv, MatMul and Gemm, per channel, int8 weights,
               uint8 activations, MinMax-calibrated on 50 ParseBench-2 pages (layout_calib.txt, none of them in the
               pages the parity and scores were measured on) drawn at 144 dpi and resized as the server resizes
  table.onnx   SLANet_plus (PaddleOCR's table structure model, Apache-2.0) as RapidAI's rapid-table ships it in ONNX
               (Apache-2.0), its constant weights turned into initializers (the same graph, the same numbers)

PB2_DIR holds ParseBench-2 (huggingface.co/datasets/llamaindex/ParseBench-2) PDFs at their dataset paths; only the
calibration pages are read. Both files rebuild byte for byte (macOS arm64) with Python 3.12 and torch 2.15.0,
transformers 5.27.1, onnx 1.23.2, onnxruntime 1.31.1, pypdfium2 5.15.2, Pillow 13.0.0, numpy 2.5.5 and
huggingface_hub 2.7.0. layout.onnx comes from a float export and a calibration: other torch or onnxruntime versions
may give other bytes, and then a parity run (parity/layout) decides. The pinned file is the one every number in the
README was measured with.
"""
import hashlib
import pathlib
import sys
import urllib.request

HERON_REPO, HERON_REV = "docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
HERON_WEIGHTS = "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c"  # model.safetensors
SLANET_URL = "https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/v2.0.0/slanet-plus.onnx"
SLANET_SRC = "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"
OUTPUTS = {
    "layout.onnx": "90a45db22f2c7ca6cd9d57cbcab12170a867759b175410c65156604e02b209cf",
    "table.onnx": "86c5eda614d8f26d4735b2f49923608caf7a1e22e15f2964d73b8cd5af07a5e3",
}
SIDE = 512


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def table(out):
    import onnx
    src = out / "slanet-plus.src.onnx"
    urllib.request.urlretrieve(SLANET_URL, src)
    if sha(src) != SLANET_SRC:
        sys.exit(f"{SLANET_URL}: unexpected SHA-256 {sha(src)}")
    m = onnx.load(str(src))
    g, keep = m.graph, []
    for n in g.node:  # top-level Constant nodes holding tensors become initializers
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value":
            t = onnx.TensorProto()
            t.CopyFrom(n.attribute[0].t)
            t.name = n.output[0]
            g.initializer.append(t)
        else:
            keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    onnx.checker.check_model(m)
    onnx.save(m, str(out / "table.onnx"))
    src.unlink()


def layout(out, pb2):
    import numpy as np
    import pypdfium2 as pdfium
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
    from onnxruntime.quantization import quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from PIL import Image

    weights = hf_hub_download(HERON_REPO, "model.safetensors", revision=HERON_REV)
    if sha(weights) != HERON_WEIGHTS:
        sys.exit(f"{HERON_REPO} model.safetensors: unexpected SHA-256 {sha(weights)}")
    model = transformers.AutoModelForObjectDetection.from_pretrained(HERON_REPO, revision=HERON_REV).eval()

    class Heron(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            o = self.m(pixel_values=x)
            return o.logits, o.pred_boxes

    fp32, pre = out / "heron-512.onnx", out / "heron-512-pre.onnx"
    torch.onnx.export(Heron(model), (torch.rand(1, 3, SIDE, SIDE),), str(fp32), input_names=["pixel_values"],
                      output_names=["logits", "pred_boxes"], opset_version=17, dynamo=False)

    def pages():
        for doc in (pathlib.Path(__file__).parent / "layout_calib.txt").read_text().splitlines():
            pdf = pdfium.PdfDocument(str(pb2 / doc))
            bgr = pdf[0].render(scale=2.0).to_numpy()[:, :, :3]
            pdf.close()
            rgb = Image.fromarray(bgr[:, :, ::-1].copy()).resize((SIDE, SIDE), Image.BILINEAR)
            yield {"pixel_values": (np.asarray(rgb, np.float32) / 255.0).transpose(2, 0, 1)[None]}

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.data = list(pages())
            self.it = iter(self.data)

        def get_next(self):
            return next(self.it, None)

        def rewind(self):
            self.it = iter(self.data)

    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(out / "layout.onnx"), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                    extra_options={"ActivationSymmetric": False, "WeightSymmetric": True,
                                   "CalibMaxIntermediateOutputs": 7})
    fp32.unlink()
    pre.unlink()


def main():
    out, pb2 = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table(out)
    layout(out, pb2)
    bad = [f for f, h in OUTPUTS.items() if sha(out / f) != h]
    for f in OUTPUTS:
        print(f"{sha(out / f)}  {f}" + ("  (not the pinned file)" if f in bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

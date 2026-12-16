import io
import json
import random
import re
import shutil
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from .config import VISION_DATASETS_DIR, VISION_MODELS_DIR
from .device_utils import detect_accelerator
from .gpu_monitor import free_cuda_memory

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _safe_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip()).strip("_")
    return clean or f"vision_{datetime.now().strftime('%Y%m%d_%H%M')}"


def scan_image_folder(folder_path: str) -> Dict[str, Any]:
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Bildordner nicht gefunden: {folder_path}")

    classes: List[Dict[str, Any]] = []
    total_images = 0

    for sub in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        imgs = [
            f
            for f in sub.rglob("*")
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        ]
        if imgs:
            classes.append({"name": sub.name, "count": len(imgs)})
            total_images += len(imgs)

    warnings: List[str] = []
    if len(classes) < 2:
        warnings.append(
            "Es werden mindestens 2 Unterordner (= Klassen) mit Bildern benötigt, z. B. ordner/klasse_a/ und ordner/klasse_b/."
        )
    small = [c["name"] for c in classes if c["count"] < 10]
    if small:
        warnings.append(
            f"Sehr wenige Bilder (<10) in Klasse(n): {', '.join(small)}. Für gute Ergebnisse sind 20+ Bilder pro Klasse empfehlenswert."
        )

    return {
        "folder_path": str(root),
        "num_classes": len(classes),
        "total_images": total_images,
        "classes": classes,
        "warnings": warnings,
    }


def create_demo_dataset() -> Dict[str, Any]:
    """Generate a lightweight 3-class synthetic shape dataset so the user can test Vision training immediately."""
    demo_dir = VISION_DATASETS_DIR / "demo_formen"
    classes = ["kreis", "rechteck", "dreieck"]
    per_class = 45
    rng = random.Random(42)

    for cls in classes:
        cls_dir = demo_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img_path = cls_dir / f"{cls}_{i:03d}.png"
            if img_path.exists():
                continue
            bg = (rng.randint(20, 70), rng.randint(20, 70), rng.randint(30, 80))
            fg = (rng.randint(120, 255), rng.randint(120, 255), rng.randint(120, 255))
            img = Image.new("RGB", (224, 224), bg)
            draw = ImageDraw.Draw(img)
            cx = rng.randint(70, 154)
            cy = rng.randint(70, 154)
            r = rng.randint(30, 62)

            if cls == "kreis":
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)
            elif cls == "rechteck":
                rw = rng.randint(30, 62)
                rh = rng.randint(25, 58)
                draw.rectangle([cx - rw, cy - rh, cx + rw, cy + rh], fill=fg)
            else:
                pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
                draw.polygon(pts, fill=fg)

            img.save(img_path)

    return scan_image_folder(str(demo_dir))


def _build_torchvision_model(arch: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False):
    import torch.nn as nn
    from torchvision import models

    arch = arch.lower()
    if arch == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=w)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=w)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=w)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=w)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=w)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "vit_b_16":
        w = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=w)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Unbekannte Vision-Architektur: {arch}")

    return model


def list_vision_models() -> List[Dict[str, Any]]:
    VISION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for folder in sorted(VISION_MODELS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not folder.is_dir():
            continue
        meta_file = folder / "vision_meta.json"
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        onnx_file = folder / "model.onnx"
        items.append(
            {
                "name": folder.name,
                "folder": str(folder),
                "arch": meta.get("arch", "resnet18"),
                "classes": meta.get("classes", []),
                "num_classes": len(meta.get("classes", [])),
                "best_val_acc": meta.get("best_val_acc"),
                "img_size": meta.get("img_size", 224),
                "epochs": meta.get("epochs"),
                "has_onnx": onnx_file.exists(),
                "onnx_path": str(onnx_file) if onnx_file.exists() else "",
                "created": meta.get("created", ""),
            }
        )
    return items


def delete_vision_model(name: str) -> Dict[str, Any]:
    safe = Path(name).name
    target = (VISION_MODELS_DIR / safe).resolve()
    if target.parent != VISION_MODELS_DIR.resolve() or not target.exists():
        raise FileNotFoundError(f"Vision-Modell '{name}' nicht gefunden.")
    shutil.rmtree(target)
    return {"ok": True, "deleted": safe}


def predict_image(model_name: str, image_bytes: bytes) -> Dict[str, Any]:
    import torch
    from torchvision import transforms

    safe = Path(model_name).name
    model_dir = (VISION_MODELS_DIR / safe).resolve()
    meta_file = model_dir / "vision_meta.json"
    weights_file = model_dir / "model.pt"
    if not meta_file.exists() or not weights_file.exists():
        raise FileNotFoundError(f"Vision-Modell '{model_name}' nicht gefunden.")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    classes: List[str] = meta["classes"]
    arch = meta["arch"]
    img_size = int(meta.get("img_size", 224))

    accel = detect_accelerator()
    device = torch.device(accel["device_str"])

    model = _build_torchvision_model(arch, num_classes=len(classes), pretrained=False)
    state_dict = torch.load(str(weights_file), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    tfm = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

    ranked = sorted(
        [{"class": classes[i], "confidence": round(probs[i] * 100, 2)} for i in range(len(classes))],
        key=lambda x: x["confidence"],
        reverse=True,
    )

    del model, tensor
    free_cuda_memory()

    return {
        "model_name": safe,
        "arch": arch,
        "top_class": ranked[0]["class"] if ranked else "",
        "top_confidence": ranked[0]["confidence"] if ranked else 0.0,
        "predictions": ranked[:8],
    }


def export_vision_onnx(model_name: str) -> Dict[str, Any]:
    import torch

    safe = Path(model_name).name
    model_dir = (VISION_MODELS_DIR / safe).resolve()
    meta_file = model_dir / "vision_meta.json"
    weights_file = model_dir / "model.pt"
    if not meta_file.exists() or not weights_file.exists():
        raise FileNotFoundError(f"Vision-Modell '{model_name}' nicht gefunden.")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    classes = meta["classes"]
    arch = meta["arch"]
    img_size = int(meta.get("img_size", 224))

    model = _build_torchvision_model(arch, num_classes=len(classes), pretrained=False)
    state_dict = torch.load(str(weights_file), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    onnx_path = model_dir / "model.onnx"
    dummy = torch.randn(1, 3, img_size, img_size)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    (model_dir / "labels.json").write_text(
        json.dumps({"classes": classes, "img_size": img_size, "arch": arch}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    return {
        "ok": True,
        "onnx_path": str(onnx_path),
        "folder": str(model_dir),
        "size_mb": size_mb,
    }


class VisionTrainerService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | loading | training | completed | stopped | error
            "model_name": "",
            "arch": "",
            "current_epoch": 0,
            "total_epochs": 0,
            "latest_train_loss": None,
            "latest_val_loss": None,
            "latest_val_acc": None,
            "best_val_acc": None,
            "history": [],
            "started_at": None,
            "elapsed_sec": 0.0,
            "message": "Bereit für Bild-Training.",
            "error": None,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(
                self.state,
                history=list(self.state["history"]),
                logs=list(self.state["logs"][-60:]),
            )
            if st["status"] in {"loading", "training"} and st["started_at"]:
                st["elapsed_sec"] = round(time.time() - st["started_at"], 1)
            return st

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop_training(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._log("Stopp angefordert – beende nach der aktuellen Epoche...")
        return self.get_status()

    def start_training(self, params: Dict[str, Any], unload_callback=None) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] in {"loading", "training"}:
                raise RuntimeError("Es läuft bereits ein Vision-Training.")
            self._stop_event.clear()
            model_name = _safe_name(params.get("model_name", "vision_model_v1"))
            self.state = {
                "status": "loading",
                "model_name": model_name,
                "arch": params.get("arch", "resnet18"),
                "current_epoch": 0,
                "total_epochs": int(params.get("epochs", 10)),
                "latest_train_loss": None,
                "latest_val_loss": None,
                "latest_val_acc": None,
                "best_val_acc": None,
                "history": [],
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "message": "Bereite Bilddatensatz & GPU vor...",
                "error": None,
                "logs": [],
            }

        params = dict(params, model_name=model_name)
        self._thread = threading.Thread(
            target=self._run, args=(params, unload_callback), daemon=True
        )
        self._thread.start()
        return self.get_status()

    def _run(self, params: Dict[str, Any], unload_callback) -> None:
        model = None
        try:
            if unload_callback:
                unload_callback()
            free_cuda_memory()

            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, Dataset
            from torchvision import transforms

            folder_path = Path(params["folder_path"])
            scan = scan_image_folder(str(folder_path))
            if scan["num_classes"] < 2:
                raise ValueError("Mindestens 2 Klassen-Unterordner mit Bildern erforderlich.")

            classes = [c["name"] for c in scan["classes"]]
            class_to_idx = {c: i for i, c in enumerate(classes)}

            # Gather all (path, label) pairs and build stratified Train/Val split
            val_split = float(params.get("val_split", 0.2))
            rng = random.Random(42)
            train_samples: List[Tuple[Path, int]] = []
            val_samples: List[Tuple[Path, int]] = []

            for c in classes:
                c_imgs = sorted(
                    f
                    for f in (folder_path / c).rglob("*")
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTS
                )
                rng.shuffle(c_imgs)
                n_val = max(1, int(round(len(c_imgs) * val_split))) if len(c_imgs) > 1 else 0
                for p in c_imgs[:n_val]:
                    val_samples.append((p, class_to_idx[c]))
                for p in c_imgs[n_val:]:
                    train_samples.append((p, class_to_idx[c]))

            self._log(
                f"Datensatz geladen: {len(classes)} Klassen ({', '.join(classes)}) | "
                f"{len(train_samples)} Training, {len(val_samples)} Validierung."
            )

            img_size = int(params.get("img_size", 224))
            augment = bool(params.get("augment", True))

            if augment:
                train_tfm = transforms.Compose(
                    [
                        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                        transforms.RandomHorizontalFlip(),
                        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]
                )
            else:
                train_tfm = transforms.Compose(
                    [
                        transforms.Resize((img_size, img_size)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]
                )

            val_tfm = transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

            class SimpleImageDataset(Dataset):
                def __init__(self, samples, tfm):
                    self.samples = samples
                    self.tfm = tfm

                def __len__(self):
                    return len(self.samples)

                def __getitem__(self, idx):
                    p, label = self.samples[idx]
                    img = Image.open(p).convert("RGB")
                    return self.tfm(img), label

            batch_size = max(1, int(params.get("batch_size", 16)))
            train_loader = DataLoader(
                SimpleImageDataset(train_samples, train_tfm),
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
            )
            val_loader = DataLoader(
                SimpleImageDataset(val_samples, val_tfm),
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
            )

            accel = detect_accelerator()
            device = torch.device(accel["device_str"])
            arch = params.get("arch", "resnet18")
            freeze_backbone = bool(params.get("freeze_backbone", False))
            epochs = max(1, int(params.get("epochs", 10)))
            lr = float(params.get("learning_rate", 3e-4))

            self._log(
                f"Backend: {accel['vendor']} ({accel['device_name']}) | Lade {arch} (ImageNet Pretrained)..."
            )
            model = _build_torchvision_model(
                arch, num_classes=len(classes), pretrained=True, freeze_backbone=freeze_backbone
            ).to(device)

            criterion = nn.CrossEntropyLoss()
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

            out_dir = VISION_MODELS_DIR / params["model_name"]
            out_dir.mkdir(parents=True, exist_ok=True)
            best_acc = -1.0

            with self._lock:
                self.state["status"] = "training"
            self._log(f"Training gestartet ({epochs} Epochen, Batch Size {batch_size}, LR {lr}).")

            for epoch in range(1, epochs + 1):
                if self._stop_event.is_set():
                    break

                model.train()
                running_loss = 0.0
                seen = 0
                for xb, yb in train_loader:
                    if self._stop_event.is_set():
                        break
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    out = model(xb)
                    loss = criterion(out, yb)
                    loss.backward()
                    optimizer.step()
                    running_loss += loss.item() * xb.size(0)
                    seen += xb.size(0)

                scheduler.step()
                train_loss = round(running_loss / max(1, seen), 4)

                # Validation
                model.eval()
                val_loss_sum = 0.0
                correct = 0
                val_seen = 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        out = model(xb)
                        loss = criterion(out, yb)
                        val_loss_sum += loss.item() * xb.size(0)
                        preds = out.argmax(dim=1)
                        correct += (preds == yb).sum().item()
                        val_seen += xb.size(0)

                val_loss = round(val_loss_sum / max(1, val_seen), 4)
                val_acc = round((correct / max(1, val_seen)) * 100, 1)

                if val_acc >= best_acc:
                    best_acc = val_acc
                    torch.save(model.state_dict(), str(out_dir / "model.pt"))

                with self._lock:
                    self.state["current_epoch"] = epoch
                    self.state["latest_train_loss"] = train_loss
                    self.state["latest_val_loss"] = val_loss
                    self.state["latest_val_acc"] = val_acc
                    self.state["best_val_acc"] = best_acc
                    self.state["history"].append(
                        {
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_acc": val_acc,
                        }
                    )

                self._log(
                    f"Epoche {epoch}/{epochs} | Train-Loss: {train_loss:.4f} | Val-Loss: {val_loss:.4f} | Val-Accuracy: {val_acc:.1f}%"
                )

            meta = {
                "model_name": params["model_name"],
                "arch": arch,
                "classes": classes,
                "img_size": img_size,
                "epochs": self.state["current_epoch"],
                "best_val_acc": best_acc if best_acc >= 0 else 0.0,
                "dataset_path": str(folder_path),
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            (out_dir / "vision_meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            with self._lock:
                self.state["status"] = "stopped" if self._stop_event.is_set() else "completed"
                self.state["elapsed_sec"] = round(
                    time.time() - (self.state["started_at"] or time.time()), 1
                )
            self._log(
                f"Fertig! Bestes Modell gespeichert unter {out_dir} (Val-Accuracy: {best_acc:.1f}%)."
            )
        except Exception as e:
            err_type = type(e).__name__
            err_detail = f"{err_type}: {e}" if str(e) else err_type
            print(traceback.format_exc(), flush=True)
            self._log(f"Vision-Fehler: {err_detail}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = err_detail
        finally:
            if model is not None:
                del model
            free_cuda_memory()


vision_trainer = VisionTrainerService()

from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile
import hashlib
import time
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from scipy.stats import wilcoxon
from .preprocessing import read_image
from .prediction import predict, probabilities, logits_for
from .robustness import corrupt
from .background_analysis import interventions
from .gradcam_analysis import heatmaps, overlay
from .xai_faithfulness import curves
from .xai_alignment import alignment, background_attribution, stability
from .calibration import metrics as calibration_metrics, ece
from .uncertainty import selective, risk_coverage

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


@dataclass
class AuditImage:
    image_id: str
    image: np.ndarray
    label: int | None
    digest: str


def _label(path: str, classes: list[str], manifest: dict[str, str]) -> int | None:
    normalized = path.replace('\\', '/')
    name = PurePosixPath(normalized).name
    value = manifest.get(normalized, manifest.get(name))
    if value is None:
        matches = [i for i, cls in enumerate(classes) if cls in PurePosixPath(normalized).parts]
        return matches[0] if len(matches) == 1 else None
    if value not in classes:
        raise ValueError(f'Unknown label {value!r} for {path}')
    return classes.index(value)


def collect_uploads(files: list, classes: list[str], manifest: dict[str, str] | None = None) -> tuple[list[AuditImage], list[dict]]:
    manifest = manifest or {}
    images: list[AuditImage] = []
    failures: list[dict] = []
    seen: dict[str, str] = {}
    used_names: set[str] = set()
    def add(name: str, data: bytes):
        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            return
        try:
            image = read_image(data)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in seen:
                failures.append({'image_id': name, 'stage': 'input', 'reason': f'Duplicate of {seen[digest]}'})
                return
            label = _label(name, classes, manifest)
            seen[digest] = name
            image_id=name
            if image_id in used_names:
                original=PurePosixPath(name)
                image_id=str(original.with_name(f'{original.stem}_{digest[:12]}{original.suffix}'))
            used_names.add(image_id)
            images.append(AuditImage(image_id, image, label, digest))
        except Exception as exc:
            failures.append({'image_id': name, 'stage': 'input', 'reason': str(exc)})
    for file in files:
        name = file.name.replace('\\', '/')
        data = file.getvalue()
        if name.lower().endswith('.zip'):
            try:
                with ZipFile(BytesIO(data)) as archive:
                    for member in archive.infolist():
                        if member.is_dir() or Path(member.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                            continue
                        safe = PurePosixPath(member.filename)
                        if safe.is_absolute() or '..' in safe.parts or member.file_size > 40_000_000:
                            failures.append({'image_id': member.filename, 'stage': 'input', 'reason': 'Unsafe path or image exceeds 40 MB'})
                            continue
                        add(member.filename, archive.read(member))
            except (BadZipFile, OSError) as exc:
                failures.append({'image_id': name, 'stage': 'input', 'reason': f'Invalid ZIP: {exc}'})
        else:
            add(name, data)
    return images, failures


def class_metrics(rows: list[dict], classes: list[str]) -> dict | None:
    labelled = [r for r in rows if r.get('true_index') is not None]
    if not labelled:
        return None
    y = np.asarray([r['true_index'] for r in labelled]); p = np.asarray([r['pred_index'] for r in labelled]); labels = list(range(len(classes)))
    return {'n': len(y), 'accuracy': float(accuracy_score(y, p)),
            'macro_precision': float(precision_score(y, p, labels=labels, average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y, p, labels=labels, average='macro', zero_division=0)),
            'macro_f1': float(f1_score(y, p, labels=labels, average='macro', zero_division=0)),
            'per_class_precision': precision_score(y, p, labels=labels, average=None, zero_division=0).tolist(),
            'per_class_recall': recall_score(y, p, labels=labels, average=None, zero_division=0).tolist(),
            'per_class_f1': f1_score(y, p, labels=labels, average=None, zero_division=0).tolist(),
            'confusion_matrix': confusion_matrix(y, p, labels=labels).tolist()}


def run_image(model, model_name: str, item: AuditImage, config: dict, device: str,
              run_h1: bool, run_h2: bool, run_h3: bool, foreground: np.ndarray | None = None,
              symptom: np.ndarray | None = None, threshold: float = .8,
              steps: int = 10, seed: int = 42, temperature: float | None = None) -> dict:
    started = time.perf_counter()
    base = predict(model, item.image, config, device)
    target = int(base['probabilities'].argmax())
    calibrated = float(probabilities(np.asarray(base['logits'])[None, :], temperature)[0, target]) if temperature is not None else None
    result = {'image_id': item.image_id, 'model': model_name, 'true_index': item.label, 'true_label': config['classes'][item.label] if item.label is not None else None,
              'pred_index': target, 'predicted_label': base['class'], 'confidence': base['confidence'],
              'raw_confidence': base['confidence'], 'calibrated_confidence': calibrated,
              'correct': target == item.label if item.label is not None else None,
              'logits': base['logits'].tolist(), 'probabilities': base['probabilities'].tolist(),
              'h1': [], 'h2': [], 'h3_corruptions': [], 'errors': [], 'h3_decision': ('Accepted' if calibrated >= threshold else 'Referred for Expert Review') if run_h3 and calibrated is not None else 'NOT EVALUATED',
              'h1_status': 'NOT EVALUATED', 'h2_evaluation': 'NOT EVALUATED'}
    if run_h1:
        schedule = {'brightness': [.75, 1.25, 1.5], 'blur': [1., 2., 3.], 'noise': [5., 10., 20.]}
        for kind, levels in schedule.items():
            for level in levels:
                try:
                    changed = corrupt(item.image, kind, level, seed)
                    outcome = predict(model, changed, config, device)
                    result['h1'].append({'image_id': item.image_id, 'model': model_name, 'corruption': kind, 'severity': level,
                        'original_prediction': base['class'], 'modified_prediction': outcome['class'],
                        'original_confidence': base['confidence'], 'modified_confidence': outcome['confidence'],
                        'confidence_difference': outcome['confidence']-base['confidence'], 'prediction_changed': outcome['class'] != base['class'],
                        'true_index': item.label, 'clean_correct': result['correct'],
                        'modified_correct': outcome['class'] == config['classes'][item.label] if item.label is not None else None,
                        'modified_index': int(outcome['probabilities'].argmax()), 'modified_logits': outcome['logits'].tolist()})
                except Exception as exc:
                    result['errors'].append({'stage': f'H1 {kind} {level}', 'reason': str(exc)})
        if foreground is not None:
            try:
                variants = interventions(item.image, foreground, seed)
                for kind, changed in variants.items():
                    if kind == 'original': continue
                    outcome = predict(model, changed, config, device)
                    result['h1'].append({'image_id': item.image_id, 'model': model_name, 'corruption': kind, 'severity': None,
                        'original_prediction': base['class'], 'modified_prediction': outcome['class'],
                        'original_confidence': base['confidence'], 'modified_confidence': outcome['confidence'],
                        'confidence_difference': outcome['confidence']-base['confidence'], 'prediction_changed': outcome['class'] != base['class'],
                        'true_index': item.label, 'clean_correct': result['correct'],
                        'modified_correct': outcome['class'] == config['classes'][item.label] if item.label is not None else None,
                        'modified_index': int(outcome['probabilities'].argmax()), 'modified_logits': outcome['logits'].tolist()})
            except Exception as exc:
                result['errors'].append({'stage': 'H1 background', 'reason': str(exc)})
        else:
            result['errors'].append({'stage': 'H1 background', 'reason': 'NOT EVALUATED: verified foreground mask unavailable'})
        complete = len([r for r in result['h1'] if r['corruption'] in schedule]) == 9
        result['h1_status'] = 'REVIEW' if not complete else ('FAIL' if any(r['prediction_changed'] for r in result['h1'] if r['corruption'] in schedule) else 'PASS')
    if run_h2:
        try:
            maps = heatmaps(model, model_name, item.image, config, device, target)
            stability_maps = {}
            for kind, level in (('brightness', 1.25), ('blur', 2.), ('noise', 10.)):
                changed = corrupt(item.image, kind, level, seed)
                changed_target = predict(model, changed, config, device)['class']
                stability_maps[kind] = (heatmaps(model, model_name, changed, config, device, target), changed_target != base['class'])
            for method, heat in maps.items():
                try:
                    faith = curves(model, item.image, heat, target, config, device, steps=steps)
                    row = {'method': method, 'target_class': base['class'], 'insertion_auc': faith['insertion_auc'],
                           'deletion_auc': faith['deletion_auc'], 'insertion': faith['insertion'].tolist(),
                           'deletion': faith['deletion'].tolist(), 'fraction': faith['fraction'].tolist(), 'heatmap': heat}
                    row['background_attribution_status'] = 'NOT EVALUATED' if foreground is None else 'EVALUATED'
                    if foreground is not None: row['background_attribution'] = background_attribution(heat, foreground)
                    healthy = item.label is not None and config['classes'][item.label].lower().startswith('healthy')
                    row['symptom_alignment_status'] = 'NOT APPLICABLE' if healthy else 'NOT EVALUATED' if symptom is None else 'EVALUATED'
                    if symptom is not None and not healthy: row.update(alignment(heat, symptom, .5))
                    for kind, (changed_maps, prediction_changed) in stability_maps.items():
                        changed_heat = changed_maps[method]
                        row[f'stability_{kind}'] = stability(heat, changed_heat)
                        row[f'prediction_changed_{kind}'] = prediction_changed
                    result['h2'].append(row)
                except Exception as exc:
                    result['errors'].append({'stage': f'H2 {method}', 'reason': str(exc)})
            result['h2_evaluation'] = 'REVIEW' if len(result['h2']) == 3 else 'NOT EVALUATED'
        except Exception as exc:
            result['errors'].append({'stage': 'H2 heatmaps', 'reason': str(exc)})
    if run_h3 and not run_h1 and temperature is not None:
        for kind, levels in {'brightness':[.75,1.25,1.5], 'blur':[1.,2.,3.], 'noise':[5.,10.,20.]}.items():
            for level in levels:
                try:
                    outcome=predict(model,corrupt(item.image,kind,level,seed),config,device)
                    result['h3_corruptions'].append({'corruption':kind,'severity':level,
                        'true_index':item.label,'modified_logits':outcome['logits'].tolist()})
                except Exception as exc:
                    result['errors'].append({'stage':f'H3 {kind} {level}','reason':str(exc)})
    if not run_h3: result['h3_decision'] = 'NOT EVALUATED'
    result['duration_seconds'] = time.perf_counter() - started
    return result


def aggregate(results: list[dict], classes: list[str], temperature: float | None = None) -> dict:
    summary = {'baseline': class_metrics(results, classes), 'h1': [], 'h2': [], 'h2_comparisons': [], 'h3': None, 'h3_corruption': []}
    h1 = [row for result in results for row in result['h1']]
    for kind, level in sorted({(r['corruption'], str(r['severity'])) for r in h1}):
        subset = [r for r in h1 if r['corruption'] == kind and str(r['severity']) == level]
        flips = float(np.mean([r['prediction_changed'] for r in subset]))
        labelled = [r for r in subset if r['true_index'] is not None]
        clean = [{'true_index': r['true_index'], 'pred_index': classes.index(r['original_prediction'])} for r in labelled]
        modified = [{'true_index': r['true_index'], 'pred_index': r['modified_index']} for r in labelled]
        before, after = class_metrics(clean, classes), class_metrics(modified, classes)
        summary['h1'].append({'corruption': kind, 'severity': level, 'n': len(subset), 'flip_rate': flips,
                              'mean_confidence_change': float(np.mean([r['confidence_difference'] for r in subset])),
                              'clean_accuracy': before['accuracy'] if before else None, 'corrupted_accuracy': after['accuracy'] if after else None,
                              'accuracy_degradation': before['accuracy']-after['accuracy'] if before else None,
                              'clean_macro_f1': before['macro_f1'] if before else None, 'corrupted_macro_f1': after['macro_f1'] if after else None,
                              'macro_f1_degradation': before['macro_f1']-after['macro_f1'] if before else None,
                              'macro_precision': after['macro_precision'] if after else None, 'macro_recall': after['macro_recall'] if after else None,
                              'per_class_precision': after['per_class_precision'] if after else None,
                              'per_class_recall': after['per_class_recall'] if after else None,
                              'per_class_f1': after['per_class_f1'] if after else None, 'confusion_matrix': after['confusion_matrix'] if after else None})
    for method in ('Grad-CAM', 'Grad-CAM++', 'Eigen-CAM'):
        rows = [r for result in results for r in result['h2'] if r['method'] == method]
        if rows:
            rng = np.random.default_rng(42)
            confidence_intervals = {}
            for key in ('insertion_auc','deletion_auc'):
                values = np.asarray([r[key] for r in rows], dtype=float)
                if len(values) >= 2:
                    draws = np.mean(rng.choice(values, size=(1000, len(values)), replace=True), axis=1)
                    confidence_intervals[f'{key}_ci_low'] = float(np.quantile(draws,.025))
                    confidence_intervals[f'{key}_ci_high'] = float(np.quantile(draws,.975))
                else:
                    confidence_intervals[f'{key}_ci_low'] = None
                    confidence_intervals[f'{key}_ci_high'] = None
            summary['h2'].append({'method': method, 'n': len(rows),
                                  **confidence_intervals,
                                  **{key: float(np.mean([r[key] for r in rows if key in r])) if any(key in r for r in rows) else None
                                     for key in ('insertion_auc','deletion_auc','iou','background_attribution','stability_brightness','stability_blur','stability_noise')}})
    for left,right in (('Grad-CAM','Grad-CAM++'),('Grad-CAM','Eigen-CAM'),('Grad-CAM++','Eigen-CAM')):
        paired = [(next((x for x in r['h2'] if x['method']==left),None),next((x for x in r['h2'] if x['method']==right),None)) for r in results]
        paired = [(a,b) for a,b in paired if a is not None and b is not None]
        if len(paired) >= 2:
            for metric in ('insertion_auc','deletion_auc'):
                diff = np.asarray([b[metric]-a[metric] for a,b in paired])
                summary['h2_comparisons'].append({'method_a':left,'method_b':right,'metric':metric,'n':len(paired),
                    'median_difference':float(np.median(diff)), 'wilcoxon_p':float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0})
    labelled = [r for r in results if r['true_index'] is not None]
    if labelled and temperature is not None:
        y = np.asarray([r['true_index'] for r in labelled]); z = np.asarray([r['logits'] for r in labelled]); p = probabilities(z, temperature)
        curve = risk_coverage(p, y)
        summary['h3'] = {'before': calibration_metrics(z, y), 'after': calibration_metrics(z, y, temperature),
                         'temperature': temperature, 'threshold_0_8': selective(p, y, .8),
                         'aurc': curve['aurc'], 'coverage_curve': curve['coverage'].tolist(), 'risk_curve': curve['risk'].tolist(),
                         'reliability_bins': ece(p, y)[1].tolist()}
        corruption_rows=h1 or [row for result in results for row in result.get('h3_corruptions',[])]
        for kind, level in sorted({(r['corruption'], str(r['severity'])) for r in corruption_rows if r['corruption'] in ('brightness','blur','noise')}):
            subset = [r for r in corruption_rows if r['corruption']==kind and str(r['severity'])==level and r['true_index'] is not None]
            if subset:
                zz=np.asarray([r['modified_logits'] for r in subset]); yy=np.asarray([r['true_index'] for r in subset]);
                summary['h3_corruption'].append({'corruption':kind,'severity':level,'n':len(subset),**calibration_metrics(zz,yy,temperature)})
    return summary

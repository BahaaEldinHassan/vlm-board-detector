# Board Annotation Schema

Each annotation file in `data/annotations/` should describe one image.

```json
{
  "image": "data/raw/captures/capture_001_color.jpg",
  "source_export": "data/exports/latest_detection.json",
  "objects": [
    {
      "label": "left 5k potentiometer knob",
      "bbox_norm_1000": [248, 330, 354, 420]
    }
  ]
}
```

Only `image` and `objects` are required.

Object rules:

- `label` should be stable and specific.
- `bbox_norm_1000` uses Qwen's 0-1000 normalized image coordinate space.
- Keep only visible objects that you want the model to learn.
- Remove wrong detections, correct bad boxes, and rename vague labels.

Recommended labels for the current board:

- `left 5k potentiometer knob`
- `lower 5k potentiometer knob`
- `right 220 ohm potentiometer knob`
- `top electrolytic capacitor`
- `lower electrolytic capacitor`
- `left transistor package`
- `right transistor package`
- `vertical resistor`
- `input terminal`
- `ground terminal`
- `corner screw`


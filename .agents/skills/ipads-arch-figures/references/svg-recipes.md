# SVG recipes

Copy-paste fragments, all in pt coordinates (viewBox unit = 1pt). Every snippet
assumes the skeleton's `<defs>` (markers + patterns) is present.

## Document skeleton

See `templates/skeleton.svg`. Key parts:

```svg
<svg xmlns="http://www.w3.org/2000/svg" width="505pt" height="150pt"
     viewBox="0 0 505 150" font-family="Helvetica, Arial, sans-serif">
  <defs>
    <!-- filled triangle arrowheads; auto-start-reverse also serves marker-start -->
    <marker id="arr"  viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#000"/></marker>
    <marker id="arrRed"  ... fill="#cc0000" .../>   <!-- same shape, red -->
    <marker id="arrBlue" ... fill="#0066cc" .../>
    <marker id="arrGray" ... fill="#888" .../>
    <pattern id="hatchRed" width="5" height="5" patternUnits="userSpaceOnUse"
             patternTransform="rotate(45)">
      <rect width="5" height="5" fill="#fff"/>
      <line x1="0" y1="0" x2="0" y2="5" stroke="#cc0000" stroke-width="2"/>
    </pattern>
    <pattern id="hatchGray" ...stroke="#999".../>
  </defs>
  <!-- content -->
</svg>
```

## Component box + centered label

```svg
<rect x="20" y="30" width="80" height="26" rx="4" fill="#dae8fc" stroke="#000" stroke-width="1"/>
<text x="60" y="46" text-anchor="middle" font-size="8" font-weight="bold">Scheduler</text>
```
Baseline for a box (y=30, h=26 → cy=43): y_text = 43 + 0.35×8 ≈ 46.
Two lines: `y="41"` and `y="50"` (step ≈ 9 for 8pt).

## Container with title (machine / subsystem boundary)

```svg
<rect x="10" y="10" width="200" height="120" rx="5" fill="#fff" stroke="#000" stroke-width="1.3"/>
<text x="18" y="23" font-size="9" font-weight="bold">GPU Server</text>
<!-- children go below y≈28 -->
```
Tinted variant: `fill="#f0f6ff"` (blue tint) / `#f4faf1` (green tint) — tints only for
top-level containers, never nest two tinted levels.

## Dashed logical group

```svg
<rect x="15" y="60" width="120" height="50" rx="4" fill="none" stroke="#555"
      stroke-width="1" stroke-dasharray="4,2.5"/>
<text x="75" y="72" text-anchor="middle" font-size="7.5" font-style="italic" fill="#555">trust boundary</text>
```
Ghost/empty slot: same but `stroke="#aaa"`, no label or gray `⋯`.

## Arrows

```svg
<!-- plain flow, leaves 2pt gap at source, head touches target border x=130 -->
<line x1="102" y1="43" x2="128" y2="43" stroke="#000" stroke-width="1" marker-end="url(#arr)"/>
<!-- bidirectional -->
<line ... marker-start="url(#arr)" marker-end="url(#arr)"/>
<!-- dashed async -->
<line ... stroke-dasharray="3,2" marker-end="url(#arr)"/>
<!-- narrated colored path (thicker) -->
<path d="M60,56 V70 H150" fill="none" stroke="#cc0000" stroke-width="1.4" marker-end="url(#arrRed)"/>
<!-- gentle curve -->
<path d="M60,56 Q60,80 120,80" fill="none" stroke="#000" stroke-width="1" marker-end="url(#arr)"/>
```
Right-angle routes (`H`/`V` path segments) look more "drawn with a tool" than diagonals;
prefer them for anything longer than a neighbor-to-neighbor hop.

## Step badge ❶ (place at arrow midpoint or beside an action)

```svg
<g><!-- badge 1 at (115,43) -->
  <circle cx="115" cy="43" r="6" fill="#000"/>
  <text x="115" y="45.8" text-anchor="middle" font-size="8" font-weight="bold" fill="#fff">1</text>
</g>
```
Secondary/parallel sequence: `fill="#fff" stroke="#000"` circle with black text.
Colored flow: circle fill = flow color. If the badge sits ON a line, the filled circle
masks it — no extra work needed.

## Fat hollow block arrow (state transition)

```svg
<!-- pointing down, tip at (x, y+26); rotate(90 ...) for rightward -->
<g transform="translate(100,60)">
  <path d="M-7,0 H7 V16 H13 L0,26 L-13,16 H-7 Z" fill="#fff" stroke="#000" stroke-width="1"/>
</g>
```

## Legend

```svg
<g font-size="7.5"><!-- horizontal strip; ~12pt per row if vertical -->
  <rect x="14" y="8" width="10" height="7" fill="#dae8fc" stroke="#000" stroke-width="0.75"/>
  <text x="27" y="14">Model parameters</text>
  <rect x="100" y="8" width="10" height="7" fill="#fff2cc" stroke="#000" stroke-width="0.75"/>
  <text x="113" y="14">KVCache</text>
  <line x1="180" y1="11.5" x2="196" y2="11.5" stroke="#cc0000" stroke-width="1.4" marker-end="url(#arrRed)"/>
  <text x="200" y="14">request path</text>
</g>
```
Boxed legend (side placement): wrap in a `stroke="#999" stroke-width="0.75"` rect.

## Memory / cell grid

```svg
<g stroke="#000" stroke-width="0.75">
  <!-- one row of 9pt cells at y=100; repeat with shifted x/y; ellipsis between groups -->
  <rect x="20" y="100" width="9" height="9" fill="#fff2cc"/>
  <rect x="29" y="100" width="9" height="9" fill="#fff2cc"/>
  <rect x="38" y="100" width="9" height="9" fill="#fff"/>       <!-- free -->
  <rect x="47" y="100" width="9" height="9" fill="url(#hatchRed)"/> <!-- dirty -->
</g>
<text x="60" y="108" font-size="8">⋯</text>
<!-- rotated region label on the left -->
<text x="14" y="105" font-size="7.5" text-anchor="middle" transform="rotate(-90 14 105)">GPU HBM</text>
```

## Execution timeline lane

```svg
<g><!-- one lane; repeat per device -->
  <text x="34" y="46" text-anchor="end" font-size="8" font-weight="bold">GPU0</text>
  <line x1="40" y1="43" x2="480" y2="43" stroke="#000" stroke-width="0.75"/>
  <rect x="60" y="37" width="26" height="12" fill="#e8e8e8" stroke="#000" stroke-width="0.75"/>
  <rect x="90" y="37" width="20" height="12" fill="url(#hatchRed)" stroke="#cc0000" stroke-width="0.75"/>
</g>
<!-- global event marker -->
<line x1="150" y1="20" x2="150" y2="95" stroke="#cc0000" stroke-width="1.2"/>
<text x="150" y="16" text-anchor="middle" font-size="7.5" fill="#cc0000" font-style="italic">Checkpoint</text>
```

## Comparison panels scaffold

```svg
<line x1="168" y1="6" x2="168" y2="128" stroke="#999" stroke-width="0.75"/>  <!-- divider -->
<line x1="336" y1="6" x2="336" y2="128" stroke="#999" stroke-width="0.75"/>
<text x="84"  y="140" text-anchor="middle" font-size="8.5" font-weight="bold">(a) Existing approach</text>
<text x="252" y="140" text-anchor="middle" font-size="8.5" font-weight="bold">(b) Strawman</text>
<text x="420" y="140" text-anchor="middle" font-size="8.5" font-weight="bold">(c) This work (Name)</text>
```
Build panel (a) inside a `<g transform="translate(0,0)">`, then copy the group with
`translate(168,0)` etc. and edit only the differences — guarantees identical inner
layout across panels.

## Callout annotation (problem / our action)

```svg
<text x="200" y="30" font-size="7.5" font-style="italic" fill="#cc0000"
      paint-order="stroke" stroke="#fff" stroke-width="2.5">SLO violation!</text>
<path d="M204,33 Q210,42 220,46" fill="none" stroke="#cc0000" stroke-width="0.9" marker-end="url(#arrRed)"/>
```
Blue variant for our mechanisms. Section cross-ref: `<text ... font-weight="bold"
fill="#cc0000">(§4.2)</text>` beside the mechanism name.

## Small icons (geometric, stroke #000 0.9pt)

```svg
<!-- chip/CPU, 14×14 at translate; pins on 4 sides -->
<g transform="translate(30,20)" stroke="#000" stroke-width="0.9" fill="#fff">
  <rect x="2" y="2" width="10" height="10" rx="1"/><rect x="4.5" y="4.5" width="5" height="5" fill="#ddd"/>
  <path d="M4,2 V0 M7,2 V0 M10,2 V0 M4,12 V14 M7,12 V14 M10,12 V14 M2,4 H0 M2,7 H0 M2,10 H0 M12,4 H14 M12,7 H14 M12,10 H14"/>
</g>
<!-- DB cylinder 20×18 -->
<g transform="translate(60,20)" stroke="#000" stroke-width="0.9">
  <path d="M0,4 v10 a10,3.5 0 0 0 20,0 v-10" fill="#fff"/>
  <ellipse cx="10" cy="4" rx="10" ry="3.5" fill="#fff"/>
</g>
<!-- stacked docs: two offset rects behind the labeled one -->
<g stroke="#000" stroke-width="0.8">
  <rect x="105" y="16" width="26" height="16" fill="#fff"/>
  <rect x="102.5" y="18.5" width="26" height="16" fill="#fff"/>
  <rect x="100" y="21" width="26" height="16" fill="#d5e8d4"/>
</g>
<!-- lock 10 wide -->
<g transform="translate(140,20)" stroke="#000" stroke-width="0.9">
  <path d="M2.5,5 V3.5 a2.5,2.5 0 0 1 5,0 V5" fill="none"/>
  <rect x="1" y="5" width="8" height="6" rx="1" fill="#fff"/>
</g>
<!-- ✗ / ✓ marks -->
<text x="170" y="30" font-size="9" font-weight="bold" fill="#cc0000">✗</text>
<text x="182" y="30" font-size="9" font-weight="bold" fill="#008000">✓</text>
```

## Mini-plot decoration (tiny axes + curve inside a diagram, NOT a data chart)

```svg
<g transform="translate(300,20)">
  <path d="M0,0 V34 H56" fill="none" stroke="#000" stroke-width="0.9" marker-start="url(#arr)" marker-end="url(#arr)"/>
  <text x="-4" y="6" text-anchor="end" font-size="7">Thpt.</text>
  <text x="52" y="43" font-size="7">Time</text>
  <path d="M2,28 H26 L34,10 H54" fill="none" stroke="#cc0000" stroke-width="1.1"/>
  <text x="36" y="7" font-size="7" fill="#cc0000" font-style="italic">SLO violation</text>
</g>
```

## Operator nodes and fan-in reductions (mechanism figures)

```svg
<!-- per-element op: a wire threading through one ⊗ node per application site -->
<g><!-- ⊗ at (100,60); legend entry: "⊗ Vec dot" -->
  <circle cx="100" cy="60" r="5" fill="#fff" stroke="#000" stroke-width="0.9"/>
  <line x1="96.5" y1="56.5" x2="103.5" y2="63.5" stroke="#000" stroke-width="0.9"/>
  <line x1="103.5" y1="56.5" x2="96.5" y2="63.5" stroke="#000" stroke-width="0.9"/>
</g>
<!-- scalar value = circle, not a data rect -->
<circle cx="100" cy="40" r="7" fill="#fff" stroke="#000" stroke-width="0.9"/>
<text x="100" y="42.8" text-anchor="middle" font-size="7" font-weight="bold">5</text>
<!-- reduction box with ALL inputs converging (never one token arrow) -->
<rect x="80" y="14" width="40" height="12" fill="#fff" stroke="#000" stroke-width="0.9"/>
<text x="100" y="22.5" text-anchor="middle" font-size="6.5">Top-K</text>
<line x1="70" y1="40" x2="84" y2="27" stroke="#000" stroke-width="0.9" marker-end="url(#arr)"/>
<line x1="100" y1="33" x2="100" y2="27" stroke="#000" stroke-width="0.9" marker-end="url(#arr)"/>
<line x1="130" y1="40" x2="116" y2="27" stroke="#000" stroke-width="0.9" marker-end="url(#arr)"/>
```

## Category as colored border (cells stay white/readable)

```svg
<!-- block of 3 cells; thick colored border encodes its type, fill stays free
     for state; legend maps border colors -->
<g>
  <rect x="60" y="8" width="34" height="14" rx="3" fill="#fff" stroke="#b85450" stroke-width="1.8"/>
  <rect x="63" y="11" width="8" height="8" fill="#fff" stroke="#000" stroke-width="0.6"/>
  <rect x="73" y="11" width="8" height="8" fill="#fff" stroke="#000" stroke-width="0.6"/>
  <rect x="83" y="11" width="8" height="8" fill="#fff" stroke="#000" stroke-width="0.6"/>
</g>
```

## Problem tag inside the victim component (concept/comparison figures)

```svg
<!-- filled red banner with white bold text, attached inside the struggling box -->
<rect x="66" y="40" width="52" height="10" rx="2" fill="#c00000" stroke="none"/>
<text x="92" y="47.3" text-anchor="middle" font-size="6.5" font-weight="bold" fill="#fff">⚠ CONGESTION</text>
<!-- state metaphors for dynamics: segmented progress pill; 💤 on idle parts -->
<g><!-- progress pill: done segments filled, stalled segment red -->
  <rect x="66" y="26" width="46" height="7" rx="3.5" fill="#fff" stroke="#000" stroke-width="0.75"/>
  <rect x="68" y="28" width="12" height="3" fill="#6c8ebf"/><rect x="82" y="28" width="12" height="3" fill="#6c8ebf"/>
  <rect x="96" y="28" width="8" height="3" fill="#cc0000"/>
</g>
```

## Typed artifact chips (repeat the SAME chip in every phase it flows through)

```svg
<!-- folded-corner doc chip; fill encodes artifact family (yellow = SQL, gray = NL) -->
<g stroke="#000" stroke-width="0.75"><!-- at (20,20), 26x16 -->
  <path d="M20,20 h20 l6,6 v10 h-26 z" fill="#fff2cc"/>
  <path d="M40,20 v6 h6" fill="none"/>
  <text x="33" y="30" text-anchor="middle" font-size="5.5" stroke="none">Original SQL</text>
</g>
<!-- DB-instance stack: 3 cylinders overlapped -->
<g stroke="#000" stroke-width="0.75" fill="#fff">
  <g transform="translate(60,18)"><path d="M0,3 v9 a7,2.5 0 0 0 14,0 v-9"/><ellipse cx="7" cy="3" rx="7" ry="2.5"/></g>
  <g transform="translate(64,22)"><path d="M0,3 v9 a7,2.5 0 0 0 14,0 v-9"/><ellipse cx="7" cy="3" rx="7" ry="2.5"/></g>
</g>
<!-- result-table grid icon -->
<g transform="translate(90,20)" stroke="#000" stroke-width="0.6">
  <rect width="14" height="12" fill="#fff"/><rect width="14" height="3.5" fill="#dae8fc"/>
  <path d="M0,7.5 h14 M4.7,0 v12 M9.3,0 v12" fill="none"/>
</g>
```

## Phase hand-off (fat hollow arrow BETWEEN phase containers)

```svg
<!-- rightward block arrow in the gap between two dashed phase containers -->
<g transform="translate(228,62)">
  <path d="M0,-5 H8 V-9 L16,0 L8,9 V5 H0 Z" fill="#fff" stroke="#000" stroke-width="0.9"/>
</g>
```

## State-variable step curve (timeline lane, e.g. buffer occupancy)

```svg
<!-- occupancy 0→1→2→1: horizontal steps with small numbers on the risers -->
<path d="M70,60 H100 V54 H140 V48 H180 V54 H220" fill="none" stroke="#2e7d32" stroke-width="1.1"/>
<g font-size="5.5" fill="#2e7d32">
  <text x="72" y="58">0</text><text x="102" y="52">1</text>
  <text x="142" y="46">2</text><text x="182" y="52">1</text>
</g>
<!-- event callout: ≤1 sentence, colored, leader arrow to the event -->
<text x="150" y="36" text-anchor="middle" font-size="6" fill="#cc0000">Consume buffers when a long frame appears</text>
<path d="M150,38 Q150,43 146,47" fill="none" stroke="#cc0000" stroke-width="0.8" marker-end="url(#arrRed)"/>
```

## Rotated side label (for layers/rows)

```svg
<text x="10" y="70" font-size="8" font-weight="bold" text-anchor="middle"
      transform="rotate(-90 10 70)">Storage</text>
```

## Gotchas

- `viewBox` numbers have no units; only the outer `width/height` carry `pt`.
- Markers inherit nothing: each colored line needs the matching colored marker.
- `orient="auto-start-reverse"` lets one marker serve both ends.
- Fonts: only cite installed families (Helvetica/Arial/Menlo on macOS); Chrome
  silently falls back otherwise and metrics shift.
- Don't use `<foreignObject>`, CSS classes, or external images — keep the SVG
  self-contained so draw.io/Illustrator can open it.
- Estimate text width ≈ 0.5×font-size per character (Helvetica average) when sizing
  boxes; verify on the rendered PNG.

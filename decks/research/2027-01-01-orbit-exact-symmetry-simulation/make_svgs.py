#!/usr/bin/env python3
"""Generate slide-scale IPADS-style SVGs for ORBIT (arXiv:2612.36121v1)."""
import os
import subprocess
import sys
import cairosvg

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
SVG_BUILDS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../.agents/skills/usenix-talk-deck/scripts/svg_builds.py")
)

DEFS = """  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#000000"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#cc0000"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#0066cc"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#2e7d32"/>
    </marker>
    <marker id="arrOrange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#d79b00"/>
    </marker>
    <marker id="arrGray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#666666"/>
    </marker>
    <pattern id="hatchRed" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#ffffff"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#cc0000" stroke-width="2.5"/>
    </pattern>
    <pattern id="hatchGray" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#f5f5f5"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#999999" stroke-width="2"/>
    </pattern>
  </defs>"""


def wrap(w, h, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" '
        f'viewBox="0 0 {w} {h}" font-family="FreeSans, Helvetica, Arial, sans-serif">\n'
        f'  <rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'{DEFS}\n{body}\n</svg>\n'
    )


def badge(cx, cy, num, fill="#1f4e79", r=14):
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>'
        f'<text x="{cx}" y="{cy+6}" text-anchor="middle" font-size="16" font-weight="bold" fill="#ffffff">{num}</text>'
    )


def node_circle(cx, cy, label, fill="#dae8fc", stroke="#000000", r=22, sw=1.5, tc="#000000"):
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        f'<text x="{cx}" y="{cy+6}" text-anchor="middle" font-size="16" font-weight="bold" fill="{tc}">{label}</text>'
    )


svgs = {}

# 1. Hook (right 55%: 480 x 340)
svgs["ob_01_hook"] = wrap(480, 340, """
  <rect x="20" y="20" width="440" height="84" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="50" text-anchor="middle" font-size="18" font-weight="bold">Cluster DSE Sweep</text>
  <text x="240" y="78" text-anchor="middle" font-size="15">32 .. 32,768 ranks x 2D/3D torus x (tp, pp, dp)</text>

  <line x1="150" y1="104" x2="120" y2="146" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="330" y1="104" x2="360" y2="146" stroke="#cc0000" stroke-width="2" marker-end="url(#arrRed)"/>

  <rect x="20" y="150" width="204" height="106" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="1.5"/>
  <text x="122" y="182" text-anchor="middle" font-size="17" font-weight="bold">Full Simulation</text>
  <text x="122" y="210" text-anchor="middle" font-size="15" fill="#444444">Simulate all N ranks</text>
  <text x="122" y="236" text-anchor="middle" font-size="15" fill="#cc0000" font-weight="bold">Slow + GBs of RAM</text>

  <rect x="256" y="150" width="204" height="106" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="358" y="182" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">1 Rank / Stage</text>
  <text x="358" y="210" text-anchor="middle" font-size="15" fill="#333333">Fast collapse</text>
  <text x="358" y="236" text-anchor="middle" font-size="15" fill="#cc0000" font-weight="bold">Breaks on rings/tori</text>

  <rect x="44" y="276" width="392" height="46" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="240" y="305" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">Goal: Fast + Exact Event Streams</text>
""")

# 2. Running example: 2-stage 8-rank system (full: 872 x 315)
svgs["ob_02_bg_toy"] = wrap(872, 315, """
  <rect x="20" y="20" width="832" height="275" rx="10" fill="#fafafa" stroke="#1f4e79" stroke-width="2" stroke-dasharray="6,4"/>
  <text x="436" y="50" text-anchor="middle" font-size="19" font-weight="bold" fill="#1f4e79">Running Example: pp = 2, 4 Ranks per Stage, Ring All-Reduce + PP</text>

  <!-- Stage 0 -->
  <rect x="52" y="76" width="768" height="82" rx="8" fill="#dae8fc" stroke="#1f4e79" stroke-width="1.5"/>
  <text x="72" y="102" font-size="15" font-weight="bold" fill="#1f4e79">Stage 0</text>
  """ + node_circle(210, 120, "0", "#d5e8d4", "#2e7d32", 24, 2.5, "#2e7d32")
    + node_circle(390, 120, "1", "#ffffff", "#000000", 24, 1.5)
    + node_circle(570, 120, "2", "#ffffff", "#000000", 24, 1.5)
    + node_circle(750, 120, "3", "#ffffff", "#000000", 24, 1.5) + """
  <line x1="234" y1="120" x2="362" y2="120" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <line x1="414" y1="120" x2="542" y2="120" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <line x1="594" y1="120" x2="722" y2="120" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <path d="M 750 96 C 750 64, 210 64, 210 92" fill="none" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <text x="480" y="90" text-anchor="middle" font-size="14" font-weight="bold" fill="#0066cc">ring edge 3 -&gt; 0 (D hops)</text>

  <!-- PP messages -->
  <line x1="210" y1="144" x2="210" y2="196" stroke="#d79b00" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#arrOrange)"/>
  <line x1="390" y1="144" x2="390" y2="196" stroke="#d79b00" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#arrOrange)"/>
  <line x1="570" y1="144" x2="570" y2="196" stroke="#d79b00" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#arrOrange)"/>
  <line x1="750" y1="144" x2="750" y2="196" stroke="#d79b00" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#arrOrange)"/>
  <text x="122" y="177" text-anchor="middle" font-size="14" font-weight="bold" fill="#b37400">PP send</text>

  <!-- Stage 1 -->
  <rect x="52" y="192" width="768" height="82" rx="8" fill="#ffe6cc" stroke="#d79b00" stroke-width="1.5"/>
  <text x="72" y="218" font-size="15" font-weight="bold" fill="#b37400">Stage 1</text>
  """ + node_circle(210, 232, "4", "#d5e8d4", "#2e7d32", 24, 2.5, "#2e7d32")
    + node_circle(390, 232, "5", "#ffffff", "#000000", 24, 1.5)
    + node_circle(570, 232, "6", "#ffffff", "#000000", 24, 1.5)
    + node_circle(750, 232, "7", "#ffffff", "#000000", 24, 1.5) + """
  <line x1="234" y1="232" x2="362" y2="232" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <line x1="414" y1="232" x2="542" y2="232" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <line x1="594" y1="232" x2="722" y2="232" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <path d="M 750 256 C 750 284, 210 284, 210 260" fill="none" stroke="#0066cc" stroke-width="2.2" marker-end="url(#arrBlue)"/>

  <text x="115" y="138" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">kept: 0</text>
  <text x="115" y="250" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">kept: 4</text>
""")

# 3. Background: Symmetric 4-node ring vs Asymmetric 4-in-8 ring (full: 872 x 315)
svgs["ob_03_bg_rings"] = wrap(872, 315, """
  <!-- Left: 4-node ring (exact) -->
  <rect x="20" y="20" width="400" height="275" rx="8" fill="#f3fbf3" stroke="#2e7d32" stroke-width="2"/>
  <text x="220" y="50" text-anchor="middle" font-size="18" font-weight="bold" fill="#2e7d32">(a) 4-Node Ring (Symmetric)</text>
  """ + node_circle(80, 118, "0", "#d5e8d4", "#2e7d32", 22, 2.5, "#2e7d32")
    + node_circle(175, 118, "1", "#ffffff", "#000000", 22, 1.5)
    + node_circle(270, 118, "2", "#ffffff", "#000000", 22, 1.5)
    + node_circle(365, 118, "3", "#ffffff", "#000000", 22, 1.5) + """
  <line x1="102" y1="118" x2="150" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="197" y1="118" x2="245" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="292" y1="118" x2="340" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 365 96 C 365 66, 80 66, 80 92" fill="none" stroke="#2e7d32" stroke-width="2.2" marker-end="url(#arrGreen)"/>
  <text x="222" y="88" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">D = 1 hop (all edges equal)</text>

  <rect x="44" y="168" width="352" height="106" rx="6" fill="#ffffff" stroke="#2e7d32" stroke-width="1.2"/>
  <text x="220" y="196" text-anchor="middle" font-size="15" font-weight="bold">Rank 3 sends at:  t = 0, 1, 2</text>
  <text x="220" y="224" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">Rank 0 assumes:   t = 0, 1, 2</text>
  <text x="220" y="256" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">3 phases finish at 3 hops = EXACT</text>

  <!-- Right: 4 adjacent nodes of 8-node ring (breaks!) -->
  <rect x="452" y="20" width="400" height="275" rx="8" fill="#fff5f5" stroke="#cc0000" stroke-width="2"/>
  <text x="652" y="50" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">(b) 4 Adjacent in 8-Node Ring</text>
  """ + node_circle(512, 118, "0", "#f8cecc", "#cc0000", 22, 2.5, "#cc0000")
    + node_circle(607, 118, "1", "#ffffff", "#000000", 22, 1.5)
    + node_circle(702, 118, "2", "#ffffff", "#000000", 22, 1.5)
    + node_circle(797, 118, "3", "#ffffff", "#000000", 22, 1.5) + """
  <line x1="534" y1="118" x2="582" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="629" y1="118" x2="677" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="724" y1="118" x2="772" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 797 96 C 797 56, 512 56, 512 92" fill="none" stroke="#cc0000" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#arrRed)"/>
  <text x="654" y="88" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">D = 3 hops (4 spare hops!)</text>

  <rect x="476" y="168" width="352" height="106" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
  <text x="652" y="196" text-anchor="middle" font-size="15" font-weight="bold">Rank 3 sends at:  t = 0, 1, 2</text>
  <text x="652" y="224" text-anchor="middle" font-size="15" fill="#cc0000" font-weight="bold">Rank 0 assumes:   t = 0, 3, 6</text>
  <text x="652" y="256" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Synth 3+3=6 vs actual 4 (9 vs 5 hops!)</text>
""")

# 4. Suitor 1: Full simulation (right 55%: 480 x 330)
svgs["ob_04_suitor_full"] = wrap(480, 330, """
  <rect x="24" y="24" width="432" height="176" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="54" text-anchor="middle" font-size="18" font-weight="bold">Simulate Every Rank (N = 8,192)</text>

  <rect x="48" y="74" width="84" height="44" rx="4" fill="#dae8fc" stroke="#000000"/>
  <text x="90" y="102" text-anchor="middle" font-size="15">r0..r15</text>
  <rect x="148" y="74" width="84" height="44" rx="4" fill="#dae8fc" stroke="#000000"/>
  <text x="190" y="102" text-anchor="middle" font-size="15">r16..r31</text>
  <rect x="248" y="74" width="84" height="44" rx="4" fill="#dae8fc" stroke="#000000"/>
  <text x="290" y="102" text-anchor="middle" font-size="15">...</text>
  <rect x="348" y="74" width="84" height="44" rx="4" fill="#dae8fc" stroke="#000000"/>
  <text x="390" y="102" text-anchor="middle" font-size="15">r8191</text>

  <rect x="48" y="136" width="384" height="42" rx="6" fill="#e1d5e7" stroke="#666666"/>
  <text x="240" y="163" text-anchor="middle" font-size="15" font-weight="bold">8,192 event queues + trace copies</text>

  <line x1="240" y1="200" x2="240" y2="236" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="48" y="242" width="384" height="62" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="240" y="269" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">100% Exact, But Slow &amp; Heavy</text>
  <text x="240" y="294" text-anchor="middle" font-size="15">379.55 s · 1,286 MB (default 8K)</text>
""")

# 5. Suitor 2: Naive 1-rank/stage (right 55%: 480 x 330)
svgs["ob_05_suitor_naive"] = wrap(480, 330, """
  <rect x="24" y="24" width="432" height="106" rx="8" fill="#ffe6cc" stroke="#d79b00" stroke-width="1.5"/>
  <text x="240" y="54" text-anchor="middle" font-size="18" font-weight="bold">Collapse Each Stage to 1 Rank</text>
  <rect x="76" y="72" width="128" height="40" rx="6" fill="#ffffff" stroke="#000000"/>
  <text x="140" y="98" text-anchor="middle" font-size="15">Stage 0 -&gt; r0</text>
  <line x1="204" y1="92" x2="272" y2="92" stroke="#d79b00" stroke-width="2" marker-end="url(#arrOrange)"/>
  <rect x="276" y="72" width="128" height="40" rx="6" fill="#ffffff" stroke="#000000"/>
  <text x="340" y="98" text-anchor="middle" font-size="15">Stage 1 -&gt; r4</text>

  <line x1="240" y1="130" x2="240" y2="168" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="24" y="174" width="432" height="130" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="240" y="204" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Fails Whenever Edge D Differs</text>
  <text x="240" y="234" text-anchor="middle" font-size="15">13 / 21 tori wrong (22.5% .. 82.0% too long)</text>
  <text x="240" y="261" text-anchor="middle" font-size="15">187 / 187 asymmetric cases wrong</text>
  <text x="240" y="288" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Up to 6,722% error on 2048x2 torus</text>
""")

# 6. Suitor 3: Comparison table (right 55%: 480 x 330)
svgs["ob_06_suitor_manual"] = wrap(480, 330, """
  <rect x="18" y="24" width="444" height="46" rx="4" fill="#1f4e79"/>
  <text x="118" y="53" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Method</text>
  <text x="248" y="53" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Speed</text>
  <text x="336" y="53" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Exact</text>
  <text x="418" y="53" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Checked</text>

  <rect x="18" y="76" width="444" height="58" fill="#f5f5f5" stroke="#cccccc"/>
  <text x="118" y="110" text-anchor="middle" font-size="15" font-weight="bold">Full Sim</text>
  <text x="248" y="110" text-anchor="middle" font-size="15" fill="#cc0000" font-weight="bold">1x</text>
  <text x="336" y="110" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">OK</text>
  <text x="418" y="110" text-anchor="middle" font-size="15" fill="#666666">n/a</text>

  <rect x="18" y="140" width="444" height="58" fill="#f5f5f5" stroke="#cccccc"/>
  <text x="118" y="174" text-anchor="middle" font-size="15" font-weight="bold">1-Rank / Stage</text>
  <text x="248" y="174" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">fast</text>
  <text x="336" y="174" text-anchor="middle" font-size="17" fill="#cc0000" font-weight="bold">X</text>
  <text x="418" y="174" text-anchor="middle" font-size="17" fill="#cc0000" font-weight="bold">X</text>

  <rect x="18" y="204" width="444" height="58" fill="#f5f5f5" stroke="#cccccc"/>
  <text x="118" y="238" text-anchor="middle" font-size="15" font-weight="bold">Manual Picking</text>
  <text x="248" y="238" text-anchor="middle" font-size="15" fill="#d79b00" font-weight="bold">varies</text>
  <text x="336" y="238" text-anchor="middle" font-size="15" fill="#d79b00" font-weight="bold">fragile</text>
  <text x="418" y="238" text-anchor="middle" font-size="17" fill="#cc0000" font-weight="bold">X</text>

  <rect x="18" y="268" width="444" height="50" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="118" y="299" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">ORBIT (ours)</text>
  <text x="248" y="299" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">up to 92x</text>
  <text x="336" y="299" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">OK</text>
  <text x="418" y="299" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">A1-A6</text>
""")

# 7. Villain (full: 872 x 300)
svgs["ob_07_villain"] = wrap(872, 300, """
  <rect x="28" y="24" width="816" height="252" rx="10" fill="#fffafa" stroke="#cc0000" stroke-width="2" stroke-dasharray="6,4"/>
  <text x="436" y="56" text-anchor="middle" font-size="19" font-weight="bold" fill="#cc0000">Three Hidden Ways Stage-Only Reduction Silently Breaks</text>

  <rect x="52" y="82" width="236" height="164" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="170" y="114" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">1. Asymmetric Hops</text>
  <text x="170" y="148" text-anchor="middle" font-size="15">Closing link on torus/ring</text>
  <text x="170" y="176" text-anchor="middle" font-size="15">spans D &gt; 1 hops</text>
  <text x="170" y="216" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">2048x2: 1,023 hops!</text>

  <rect x="318" y="82" width="236" height="164" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="436" y="114" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">2. Reversed / Unaligned</text>
  <text x="436" y="148" text-anchor="middle" font-size="15">DP reflection flips ring</text>
  <text x="436" y="176" text-anchor="middle" font-size="15">direction or peer order</text>
  <text x="436" y="216" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Breaks all 16 kept ranks</text>

  <rect x="584" y="82" width="236" height="164" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="702" y="114" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">3. Open PP Boundary</text>
  <text x="702" y="148" text-anchor="middle" font-size="15">Omitting a rank's PP</text>
  <text x="702" y="176" text-anchor="middle" font-size="15">peer drops synchronization</text>
  <text x="702" y="216" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Rank 0: 50.2% too early</text>
""")

# 8. Dark dilemma (full: 872 x 300)
svgs["ob_08_dark_dilemma"] = wrap(872, 300, """
  <rect x="28" y="26" width="388" height="248" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="2"/>
  <text x="222" y="58" text-anchor="middle" font-size="18" font-weight="bold">(a) Keep Every Rank</text>
  <rect x="64" y="88" width="316" height="62" rx="6" fill="#dae8fc" stroke="#000000"/>
  <text x="222" y="124" text-anchor="middle" font-size="16" font-weight="bold">N = 8,192 or 32,768 ranks</text>
  <line x1="222" y1="150" x2="222" y2="188" stroke="#666666" stroke-width="2.2" marker-end="url(#arrGray)"/>
  <rect x="64" y="192" width="316" height="58" rx="6" fill="#ffffff" stroke="#666666"/>
  <text x="222" y="220" text-anchor="middle" font-size="16" font-weight="bold" fill="#444444">Exact, but DSE stalls</text>
  <text x="222" y="241" text-anchor="middle" font-size="14" fill="#666666">hundreds of sec &amp; GBs/run</text>

  <text x="436" y="160" text-anchor="middle" font-size="22" font-weight="bold" fill="#cc0000">vs</text>

  <rect x="456" y="26" width="388" height="248" rx="8" fill="#fff5f5" stroke="#cc0000" stroke-width="2"/>
  <text x="650" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">(b) Collapse Too Hard</text>
  <rect x="492" y="88" width="316" height="62" rx="6" fill="#f8cecc" stroke="#cc0000"/>
  <text x="650" y="124" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">1 rank / stage (blind)</text>
  <line x1="650" y1="150" x2="650" y2="188" stroke="#cc0000" stroke-width="2.2" marker-end="url(#arrRed)"/>
  <rect x="492" y="192" width="316" height="58" rx="6" fill="#ffffff" stroke="#cc0000"/>
  <text x="650" y="220" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Silently picks WRONG torus</text>
  <text x="650" y="241" text-anchor="middle" font-size="14" fill="#cc0000">32K DSE: +31% slower winner</text>
""")

# 9. Insight (full: 872 x 295)
svgs["ob_09_insight"] = wrap(872, 295, """
  <!-- Before -->
  <rect x="24" y="24" width="376" height="247" rx="8" fill="#fff5f5" stroke="#cc0000" stroke-width="1.5"/>
  <text x="212" y="54" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">Before: Assume Uniform Stage</text>
  <rect x="58" y="84" width="308" height="66" rx="6" fill="#ffffff" stroke="#cc0000"/>
  <text x="212" y="114" text-anchor="middle" font-size="16">Same pipeline stage == same behavior</text>
  <text x="212" y="137" text-anchor="middle" font-size="14" fill="#cc0000">(ignores topology hops &amp; peers)</text>
  <line x1="212" y1="150" x2="212" y2="186" stroke="#cc0000" stroke-width="2" marker-end="url(#arrRed)"/>
  <rect x="78" y="190" width="268" height="52" rx="6" fill="#f8cecc" stroke="#cc0000"/>
  <text x="212" y="222" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Fake sender timing (wrong!)</text>

  <line x1="408" y1="148" x2="462" y2="148" stroke="#2e7d32" stroke-width="3" marker-end="url(#arrGreen)"/>

  <!-- Ours -->
  <rect x="472" y="24" width="376" height="247" rx="8" fill="#f3fbf3" stroke="#2e7d32" stroke-width="2"/>
  <text x="660" y="54" text-anchor="middle" font-size="18" font-weight="bold" fill="#2e7d32">ORBIT: Quotient by Exact Symmetry</text>
  <rect x="506" y="84" width="308" height="66" rx="6" fill="#ffffff" stroke="#2e7d32"/>
  <text x="660" y="114" text-anchor="middle" font-size="16" font-weight="bold">G acts on (topology, sched, PP)</text>
  <text x="660" y="137" text-anchor="middle" font-size="14" fill="#2e7d32">Equivariant sender == same send times</text>
  <line x1="660" y1="150" x2="660" y2="186" stroke="#2e7d32" stroke-width="2" marker-end="url(#arrGreen)"/>
  <rect x="526" y="190" width="268" height="52" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="660" y="222" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">1 kept rank per orbit = EXACT</text>
""")

# 10. Overview pipeline (full: 872 x 310)
svgs["ob_10_overview"] = wrap(872, 310, """
  <rect x="18" y="26" width="194" height="196" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="115" y="58" text-anchor="middle" font-size="17" font-weight="bold">Inputs</text>
  <rect x="34" y="76" width="162" height="36" rx="4" fill="#ffffff" stroke="#666666"/>
  <text x="115" y="100" text-anchor="middle" font-size="15">Topology (D, C)</text>
  <rect x="34" y="122" width="162" height="36" rx="4" fill="#ffffff" stroke="#666666"/>
  <text x="115" y="146" text-anchor="middle" font-size="15">TP / PP / DP + Ring/HD</text>
  <rect x="34" y="168" width="162" height="36" rx="4" fill="#ffffff" stroke="#666666"/>
  <text x="115" y="192" text-anchor="middle" font-size="15">Workload traces</text>

  <line x1="212" y1="124" x2="240" y2="124" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="244" y="26" width="176" height="196" rx="8" fill="#dae8fc" stroke="#1f4e79" stroke-width="2"/>
  """ + badge(268, 52, "1", "#1f4e79") + """
  <text x="342" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#1f4e79">Group &amp; Orbits</text>
  <text x="332" y="102" text-anchor="middle" font-size="15">Find automorphisms</text>
  <text x="332" y="128" text-anchor="middle" font-size="15">that preserve D, C,</text>
  <text x="332" y="154" text-anchor="middle" font-size="15">peer maps &amp; PP</text>
  <text x="332" y="192" text-anchor="middle" font-size="14" font-weight="bold" fill="#1f4e79">16x8 torus -&gt; 8 ranks</text>

  <line x1="420" y1="124" x2="448" y2="124" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="452" y="26" width="176" height="196" rx="8" fill="#ffe6cc" stroke="#d79b00" stroke-width="2"/>
  """ + badge(476, 52, "2", "#d79b00") + """
  <text x="550" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#b37400">Check A1-A6</text>
  <text x="540" y="102" text-anchor="middle" font-size="15">A2, A4, A5 proven</text>
  <text x="540" y="128" text-anchor="middle" font-size="15">A1, A3, A6 checked</text>
  <text x="540" y="154" text-anchor="middle" font-size="15">template vs all-trace</text>
  <text x="540" y="192" text-anchor="middle" font-size="14" font-weight="bold" fill="#b37400">Fail -&gt; fall back</text>

  <line x1="628" y1="124" x2="656" y2="124" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="660" y="26" width="194" height="196" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  """ + badge(684, 52, "3", "#2e7d32") + """
  <text x="768" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Synthesize &amp; Sim</text>
  <text x="757" y="102" text-anchor="middle" font-size="15">Retain R orbit reps</text>
  <text x="757" y="128" text-anchor="middle" font-size="15">Replay dropped sends</text>
  <text x="757" y="154" text-anchor="middle" font-size="15">via Eq. (6) shift</text>
  <text x="757" y="192" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">Exact finish + log</text>

  <rect x="18" y="244" width="836" height="46" rx="8" fill="#eef4fa" stroke="#1f4e79" stroke-width="1.5"/>
  <text x="436" y="273" text-anchor="middle" font-size="15" font-weight="bold" fill="#1f4e79">Mechanized in Lean 4: Theorem 1, Eq. (6) sender replay, and A2 symmetry condition</text>
""")

# 11. Q1 Problem (right 55%: 480 x 320)
svgs["ob_11_q1_problem"] = wrap(480, 320, """
  <rect x="20" y="20" width="440" height="280" rx="8" fill="#f5f5f5" stroke="#1f4e79" stroke-width="1.5"/>
  <text x="240" y="50" text-anchor="middle" font-size="18" font-weight="bold" fill="#1f4e79">Why 16x8 Torus Retains 8 Ranks</text>

  <!-- Grid representing DP ring x TP/PP -->
  <rect x="52" y="76" width="376" height="148" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="240" y="100" text-anchor="middle" font-size="14" font-weight="bold">16 x 8 Torus Grid (4x4 tile repeats)</text>
  <!-- 4x2 kept orbit reps -->
  <circle cx="112" cy="142" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="112" y="147" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r0</text>
  <circle cx="196" cy="142" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="196" y="147" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r1</text>
  <circle cx="280" cy="142" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="280" y="147" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r2</text>
  <circle cx="364" cy="142" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="364" y="147" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r3</text>

  <circle cx="112" cy="192" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="112" y="197" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r4</text>
  <circle cx="196" cy="192" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="196" y="197" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r5</text>
  <circle cx="280" cy="192" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="280" y="197" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r6</text>
  <circle cx="364" cy="192" r="14" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="364" y="197" text-anchor="middle" font-size="13" font-weight="bold" fill="#2e7d32">r7</text>

  <rect x="52" y="240" width="376" height="44" rx="6" fill="#dae8fc" stroke="#1f4e79"/>
  <text x="240" y="268" text-anchor="middle" font-size="15" font-weight="bold" fill="#1f4e79">8 orbits (2x4) — naive keeps only 2!</text>
""")

# 12. Q1 Mechanism BUILD (3 states): Group orbits + PP closure Eq (4)
svgs["ob_12_q1_mech"] = wrap(872, 315, """
  <g data-build="1" data-dim-after="1">
    <rect x="20" y="26" width="256" height="260" rx="8" fill="#dae8fc" stroke="#1f4e79" stroke-width="2" data-hot="1"/>
    <text x="148" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#1f4e79">Step 1: Valid Shifts g in G</text>
    <rect x="40" y="78" width="216" height="46" rx="5" fill="#ffffff" stroke="#1f4e79"/>
    <text x="148" y="106" text-anchor="middle" font-size="15">D(g(u),g(v)) = D(u,v)</text>
    <rect x="40" y="138" width="216" height="46" rx="5" fill="#ffffff" stroke="#1f4e79"/>
    <text x="148" y="166" text-anchor="middle" font-size="15">C(g(u),g(v)) = C(u,v)</text>
    <rect x="40" y="198" width="216" height="64" rx="5" fill="#eef4fa" stroke="#1f4e79"/>
    <text x="148" y="226" text-anchor="middle" font-size="14" font-weight="bold">Preserves ring direction</text>
    <text x="148" y="248" text-anchor="middle" font-size="14">(no DP reflection!)</text>
  </g>
  <g data-build="2" data-dim-after="2">
    <line x1="276" y1="156" x2="306" y2="156" stroke="#000000" stroke-width="2.5" marker-end="url(#arr)"/>
    <rect x="310" y="26" width="256" height="260" rx="8" fill="#ffe6cc" stroke="#d79b00" stroke-width="2" data-hot="2"/>
    <text x="438" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#b37400">Step 2: PP Closure Eq. (4)</text>
    """ + node_circle(378, 122, "0", "#d5e8d4", "#2e7d32", 20, 2, "#2e7d32")
      + node_circle(498, 122, "4", "#d5e8d4", "#2e7d32", 20, 2, "#2e7d32") + """
    <line x1="398" y1="122" x2="474" y2="122" stroke="#d79b00" stroke-width="2.5" marker-end="url(#arrOrange)"/>
    <text x="438" y="108" text-anchor="middle" font-size="13" font-weight="bold" fill="#b37400">PP peer</text>
    <rect x="330" y="168" width="216" height="94" rx="5" fill="#ffffff" stroke="#d79b00"/>
    <text x="438" y="196" text-anchor="middle" font-size="14" font-weight="bold">If r is kept &amp; PP talks</text>
    <text x="438" y="220" text-anchor="middle" font-size="14">to peer p, orbit(p) must</text>
    <text x="438" y="244" text-anchor="middle" font-size="14" font-weight="bold" fill="#b37400">be kept as well (A5)</text>
  </g>
  <g data-build="3">
    <line x1="566" y1="156" x2="596" y2="156" stroke="#000000" stroke-width="2.5" marker-end="url(#arr)"/>
    <rect x="600" y="26" width="252" height="260" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2" data-hot="3"/>
    <text x="726" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Step 3: Orbit Partition</text>
    <rect x="620" y="84" width="212" height="46" rx="5" fill="#ffffff" stroke="#2e7d32"/>
    <text x="726" y="112" text-anchor="middle" font-size="15">8 of 21 tori -&gt; 2 ranks</text>
    <rect x="620" y="140" width="212" height="46" rx="5" fill="#ffffff" stroke="#2e7d32"/>
    <text x="726" y="168" text-anchor="middle" font-size="15">10 of 21 tori -&gt; 8 ranks</text>
    <rect x="620" y="196" width="212" height="46" rx="5" fill="#ffffff" stroke="#2e7d32"/>
    <text x="726" y="224" text-anchor="middle" font-size="15">3 of 21 tori -&gt; 32 ranks</text>
    <text x="726" y="269" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">Exact partition of 128 ranks</text>
  </g>
""")

# 13. Q2 Problem: Table I assumptions A1-A6 (right 55%: 480 x 330)
svgs["ob_13_q2_problem"] = wrap(480, 330, """
  <rect x="18" y="20" width="444" height="42" rx="4" fill="#1f4e79"/>
  <text x="64" y="47" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">ID</text>
  <text x="234" y="47" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Condition (Table I)</text>
  <text x="412" y="47" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Check</text>

  <rect x="18" y="66" width="444" height="38" fill="#f5f5f5" stroke="#dddddd"/>
  <text x="64" y="91" text-anchor="middle" font-size="15" font-weight="bold">A1</text>
  <text x="234" y="91" text-anchor="middle" font-size="14">Receive completion semantics</text>
  <text x="412" y="91" text-anchor="middle" font-size="14" font-weight="bold" fill="#1f4e79">S</text>

  <rect x="18" y="108" width="444" height="38" fill="#eef9ee" stroke="#dddddd"/>
  <text x="64" y="133" text-anchor="middle" font-size="15" font-weight="bold">A2</text>
  <text x="234" y="133" text-anchor="middle" font-size="14">Sender symmetry (no flip!)</text>
  <text x="412" y="133" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">check</text>

  <rect x="18" y="150" width="444" height="38" fill="#f5f5f5" stroke="#dddddd"/>
  <text x="64" y="175" text-anchor="middle" font-size="15" font-weight="bold">A3</text>
  <text x="234" y="175" text-anchor="middle" font-size="14">Equivariance + local tie-break</text>
  <text x="412" y="175" text-anchor="middle" font-size="14" font-weight="bold" fill="#1f4e79">S</text>

  <rect x="18" y="192" width="444" height="38" fill="#eef9ee" stroke="#dddddd"/>
  <text x="64" y="217" text-anchor="middle" font-size="15" font-weight="bold">A4</text>
  <text x="234" y="217" text-anchor="middle" font-size="14">Phase alignment across orbits</text>
  <text x="412" y="217" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">S + check</text>

  <rect x="18" y="234" width="444" height="38" fill="#eef9ee" stroke="#dddddd"/>
  <text x="64" y="259" text-anchor="middle" font-size="15" font-weight="bold">A5</text>
  <text x="234" y="259" text-anchor="middle" font-size="14">PP closure Eq. (4)</text>
  <text x="412" y="259" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">check</text>

  <rect x="18" y="276" width="444" height="38" fill="#fff5f5" stroke="#cc0000"/>
  <text x="64" y="301" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">A6</text>
  <text x="234" y="301" text-anchor="middle" font-size="14">Isolation (fixed D, C)</text>
  <text x="412" y="301" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">S (boundary)</text>
""")

# 14. Q2 Mechanism BUILD (3 states): A2 violation & A5 violation ablations
svgs["ob_14_q2_mech"] = wrap(872, 315, """
  <g data-build="1" data-dim-after="1">
    <rect x="20" y="26" width="268" height="260" rx="8" fill="#fff5f5" stroke="#cc0000" stroke-width="2" data-hot="1"/>
    <text x="154" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Break A2: DP Reflection</text>
    <text x="154" y="84" text-anchor="middle" font-size="14">32x2 torus: x_k -&gt; 15 - x_k</text>
    <rect x="44" y="106" width="220" height="58" rx="5" fill="#ffffff" stroke="#cc0000"/>
    <text x="154" y="132" text-anchor="middle" font-size="14">Clockwise ring mapped to</text>
    <text x="154" y="152" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">counter-clockwise ring</text>
    <rect x="44" y="190" width="220" height="68" rx="5" fill="#f8cecc" stroke="#cc0000"/>
    <text x="154" y="220" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">ALL 16 kept ranks</text>
    <text x="154" y="244" text-anchor="middle" font-size="14">break event streams!</text>
  </g>
  <g data-build="2" data-dim-after="2">
    <rect x="304" y="26" width="268" height="260" rx="8" fill="#fff5f5" stroke="#cc0000" stroke-width="2" data-hot="2"/>
    <text x="438" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Break A5: Drop PP Peer</text>
    <text x="438" y="84" text-anchor="middle" font-size="14">32-node switch, omit PP peer</text>
    <rect x="328" y="106" width="220" height="58" rx="5" fill="#ffffff" stroke="#cc0000"/>
    <text x="438" y="132" text-anchor="middle" font-size="14">Stage 0 waits on dropped</text>
    <text x="438" y="152" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">Stage 1 peer msg</text>
    <rect x="328" y="190" width="220" height="68" rx="5" fill="#f8cecc" stroke="#cc0000"/>
    <text x="438" y="220" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">50.2% too early</text>
    <text x="438" y="244" text-anchor="middle" font-size="14">on rank 0 finish time!</text>
  </g>
  <g data-build="3">
    <rect x="588" y="26" width="264" height="260" rx="8" fill="#f3fbf3" stroke="#2e7d32" stroke-width="2" data-hot="3"/>
    <text x="720" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">ORBIT Checker Modes</text>
    <rect x="610" y="88" width="220" height="72" rx="5" fill="#d5e8d4" stroke="#2e7d32"/>
    <text x="720" y="118" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Template check</text>
    <text x="720" y="142" text-anchor="middle" font-size="14">0.06 s on 8,192 ranks</text>
    <rect x="610" y="182" width="220" height="76" rx="5" fill="#eef4fa" stroke="#1f4e79"/>
    <text x="720" y="212" text-anchor="middle" font-size="15" font-weight="bold" fill="#1f4e79">All-trace check</text>
    <text x="720" y="236" text-anchor="middle" font-size="14">Exact when traces differ</text>
    <text x="720" y="253" text-anchor="middle" font-size="13" fill="#444444">per-rank (sum-of-hops)</text>
  </g>
""")

# 15. Q3 Problem: How to replay dropped senders without simulating them? (right 55%: 480 x 320)
svgs["ob_15_q3_problem"] = wrap(480, 320, """
  <rect x="20" y="22" width="440" height="276" rx="8" fill="#fff8ec" stroke="#d79b00" stroke-width="1.5"/>
  <text x="240" y="52" text-anchor="middle" font-size="18" font-weight="bold" fill="#b37400">Who Sends to Kept Rank r = 0?</text>

  """ + node_circle(92, 134, "0", "#d5e8d4", "#2e7d32", 24, 2.5, "#2e7d32")
    + node_circle(210, 134, "1", "#eeeeee", "#999999", 22, 1.5, "#666666")
    + node_circle(306, 134, "2", "#eeeeee", "#999999", 22, 1.5, "#666666")
    + node_circle(402, 134, "3", "#ffe6cc", "#d79b00", 24, 2, "#b37400") + """
  <path d="M 402 110 C 402 58, 92 58, 92 106" fill="none" stroke="#d79b00" stroke-width="2.5" stroke-dasharray="5,3" marker-end="url(#arrOrange)"/>
  <text x="246" y="96" text-anchor="middle" font-size="14" font-weight="bold" fill="#b37400">dropped sender s = 3 -&gt; kept r = 0</text>

  <rect x="44" y="182" width="392" height="92" rx="6" fill="#ffffff" stroke="#d79b00"/>
  <text x="240" y="210" text-anchor="middle" font-size="15" font-weight="bold">Rank 3 is NOT simulated!</text>
  <text x="240" y="236" text-anchor="middle" font-size="15">Naive guesses 3's timing using edge D</text>
  <text x="240" y="260" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Wrong whenever D(3,0) != D(0,1)</text>
""")

# 16. Q3 Mechanism BUILD (3 states): Eq. (6) replay & Lean 4 theorem
svgs["ob_16_q3_mech"] = wrap(872, 315, """
  <g data-build="1" data-dim-after="1">
    <rect x="20" y="26" width="256" height="260" rx="8" fill="#dae8fc" stroke="#1f4e79" stroke-width="2" data-hot="1"/>
    <text x="148" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#1f4e79">1. Find Orbit Rep s_rep</text>
    <rect x="40" y="86" width="216" height="62" rx="5" fill="#ffffff" stroke="#1f4e79"/>
    <text x="148" y="114" text-anchor="middle" font-size="15">For dropped sender s:</text>
    <text x="148" y="138" text-anchor="middle" font-size="15" font-weight="bold" fill="#1f4e79">s = g(s_rep), g in G</text>
    <rect x="40" y="170" width="216" height="84" rx="5" fill="#eef4fa" stroke="#1f4e79"/>
    <text x="148" y="200" text-anchor="middle" font-size="15">4-in-8 ring example:</text>
    <text x="148" y="224" text-anchor="middle" font-size="14" font-weight="bold">s = 3 maps to s_rep = 0</text>
    <text x="148" y="244" text-anchor="middle" font-size="14">(s_rep IS simulated!)</text>
  </g>
  <g data-build="2" data-dim-after="2">
    <line x1="276" y1="156" x2="306" y2="156" stroke="#000000" stroke-width="2.5" marker-end="url(#arr)"/>
    <rect x="310" y="26" width="256" height="260" rx="8" fill="#ffe6cc" stroke="#d79b00" stroke-width="2" data-hot="2"/>
    <text x="438" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#b37400">2. Replay via Eq. (6)</text>
    <rect x="330" y="86" width="216" height="72" rx="5" fill="#ffffff" stroke="#d79b00"/>
    <text x="438" y="114" text-anchor="middle" font-size="15" font-weight="bold">send_t(s) = send_t(s_rep)</text>
    <text x="438" y="140" text-anchor="middle" font-size="14" fill="#b37400">same send time by A2+A3</text>
    <rect x="330" y="178" width="216" height="76" rx="5" fill="#fff8ec" stroke="#d79b00"/>
    <text x="438" y="206" text-anchor="middle" font-size="15" font-weight="bold">arrive_t(s-&gt;r) =</text>
    <text x="438" y="232" text-anchor="middle" font-size="15">send_t + D(s,r) + C</text>
  </g>
  <g data-build="3">
    <line x1="566" y1="156" x2="596" y2="156" stroke="#000000" stroke-width="2.5" marker-end="url(#arr)"/>
    <rect x="600" y="26" width="252" height="260" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2" data-hot="3"/>
    <text x="726" y="56" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">3. Exactness (Theorem 1)</text>
    <rect x="620" y="86" width="212" height="68" rx="5" fill="#ffffff" stroke="#2e7d32"/>
    <text x="726" y="116" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">664 / 664 exact</text>
    <text x="726" y="140" text-anchor="middle" font-size="14">times + event streams</text>
    <rect x="620" y="174" width="212" height="80" rx="5" fill="#eef9ee" stroke="#2e7d32"/>
    <text x="726" y="204" text-anchor="middle" font-size="15" font-weight="bold">Lean 4 Verified</text>
    <text x="726" y="226" text-anchor="middle" font-size="14">Abstract model proof</text>
    <text x="726" y="245" text-anchor="middle" font-size="13" fill="#666666">(excl. C++ queue impl)</text>
  </g>
""")

# 17. Q3 Example: 1-stage trace breakdown of 8192 -> 2 (right 55%: 480 x 320)
svgs["ob_17_q3_breakdown"] = wrap(480, 320, """
  <rect x="20" y="20" width="440" height="280" rx="8" fill="#eef4fa" stroke="#1f4e79" stroke-width="1.5"/>
  <text x="240" y="50" text-anchor="middle" font-size="18" font-weight="bold" fill="#1f4e79">Where 8,192 -&gt; 2 Time Goes</text>

  <!-- Full bar -->
  <text x="44" y="92" font-size="15" font-weight="bold">Full 8,192 ranks (379.55 s)</text>
  <rect x="44" y="102" width="26" height="44" fill="#d79b00" stroke="#000000"/>
  <rect x="70" y="102" width="366" height="44" fill="#cc0000" stroke="#000000"/>
  <text x="253" y="130" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">sim: 351 s</text>
  <text x="86" y="166" font-size="13" fill="#b37400" font-weight="bold">trace: 25.8 s</text>

  <!-- ORBIT bar -->
  <text x="44" y="206" font-size="15" font-weight="bold" fill="#2e7d32">ORBIT 2 ranks (4.59 s, 83x)</text>
  <rect x="44" y="216" width="120" height="44" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.8"/>
  <text x="104" y="244" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">trace: 4.3 s</text>
  <rect x="164" y="216" width="18" height="44" fill="#1f4e79" stroke="#000000"/>
  <rect x="182" y="216" width="10" height="44" fill="#666666" stroke="#000000"/>
  <text x="296" y="236" text-anchor="middle" font-size="14" font-weight="bold" fill="#1f4e79">check: 0.06 s · sim: 0.03 s</text>
  <text x="296" y="256" text-anchor="middle" font-size="13" fill="#666666">(trace gen now dominates!)</text>
""")

# 18. Putting it together (full: 872 x 305)
svgs["ob_18_together"] = wrap(872, 305, """
  <rect x="20" y="26" width="256" height="192" rx="8" fill="#dae8fc" stroke="#1f4e79" stroke-width="2"/>
  """ + badge(44, 52, "1", "#1f4e79") + """
  <text x="158" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#1f4e79">Symmetry Orbits</text>
  <text x="148" y="102" text-anchor="middle" font-size="15">Preserves D, C, ring</text>
  <text x="148" y="128" text-anchor="middle" font-size="15">direction &amp; PP closure</text>
  <text x="148" y="164" text-anchor="middle" font-size="15" font-weight="bold" fill="#1f4e79">465 / 468 reduced</text>
  <text x="148" y="190" text-anchor="middle" font-size="14">(default rule, 4K ranks)</text>

  <line x1="276" y1="122" x2="304" y2="122" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="308" y="26" width="256" height="192" rx="8" fill="#ffe6cc" stroke="#d79b00" stroke-width="2"/>
  """ + badge(332, 52, "2", "#d79b00") + """
  <text x="446" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#b37400">Checked A1-A6</text>
  <text x="436" y="102" text-anchor="middle" font-size="15">Flags broken symmetry</text>
  <text x="436" y="128" text-anchor="middle" font-size="15">&amp; falls back safely</text>
  <text x="436" y="164" text-anchor="middle" font-size="15" font-weight="bold" fill="#b37400">0.06 s template check</text>
  <text x="436" y="190" text-anchor="middle" font-size="14">(A6 marks congestion)</text>

  <line x1="564" y1="122" x2="592" y2="122" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="596" y="26" width="256" height="192" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  """ + badge(620, 52, "3", "#2e7d32") + """
  <text x="734" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Exact Replay (Eq. 6)</text>
  <text x="724" y="102" text-anchor="middle" font-size="15">Synthesizes dropped</text>
  <text x="724" y="128" text-anchor="middle" font-size="15">sender timestamps</text>
  <text x="724" y="164" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">664 / 664 exact</text>
  <text x="724" y="190" text-anchor="middle" font-size="14">(Lean 4 + ASTRA-sim)</text>

  <rect x="20" y="238" width="832" height="48" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="436" y="268" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">92x faster 468-design DSE · 72.8x median RAM saved · 32K winner 76.2 ms (vs naive 100.1 ms)</text>
""")

# Write SVGs and render PNGs + multi-state builds
BUILD_NAMES = {"ob_12_q1_mech", "ob_14_q2_mech", "ob_16_q3_mech"}

for name, content in svgs.items():
    svg_path = os.path.join(OUT, f"{name}.svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(content)
    if name in BUILD_NAMES:
        subprocess.run([sys.executable, SVG_BUILDS, svg_path, "--out", OUT, "--scale", "3"], check=True)
    else:
        png_path = os.path.join(OUT, f"{name}.png")
        cairosvg.svg2png(url=svg_path, write_to=png_path, scale=3, background_color="white")

print(f"Generated {len(svgs)} SVGs (+ 3x3 build states) in {OUT}")

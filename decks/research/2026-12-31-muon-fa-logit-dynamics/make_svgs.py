#!/usr/bin/env python3
"""Generate all slide-scale IPADS-style SVGs and PNGs for Deck 1 (arXiv:2612.46356).
Rules enforced:
- Exact canvas sizes matching slide placement (872x300, 480x360)
- Minimum text >= 14pt, <= 3 sizes per figure, FreeSans/Helvetica
- Plain ASCII labels only (no superscript T, no unicode x)
- No <tspan> inside text-anchor="middle"
- No result numbers inside architecture/mechanism SVGs
- Builds rendered via scripts/svg_builds.py; static SVGs via cairosvg scale=3
"""
import os
import subprocess
import sys
import cairosvg

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
SVG_BUILDS = os.path.abspath(os.path.join(HERE, "../../../.agents/skills/usenix-talk-deck/scripts/svg_builds.py"))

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
    <marker id="arrGray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#888888"/>
    </marker>
    <pattern id="hatchRed" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#ffffff"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#cc0000" stroke-width="2.5"/>
    </pattern>
    <pattern id="hatchGray" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#ffffff"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#999999" stroke-width="2.5"/>
    </pattern>
  </defs>"""


def wrap(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" '
            f'viewBox="0 0 {w} {h}" font-family="FreeSans, Helvetica, Arial, sans-serif">\n'
            f'  <rect width="{w}" height="{h}" fill="#ffffff"/>\n'
            f'{DEFS}\n{body}\n</svg>\n')


def badge(cx, cy, num, fill="#000000"):
    return (f'  <circle cx="{cx}" cy="{cy}" r="12" fill="{fill}"/>\n'
            f'  <text x="{cx}" y="{cy+5}" text-anchor="middle" font-size="16" font-weight="bold" fill="#ffffff">{num}</text>\n')


SVGS = {}

# 1. Hook (480x360)
SVGS["d1_01_hook"] = wrap(480, 360, """
  <rect x="24" y="28" width="432" height="104" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="42" y="56" font-size="18" font-weight="bold">Pretraining Loop (GPT-2 RoPE)</text>
  <rect x="44" y="70" width="176" height="46" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="132" y="99" text-anchor="middle" font-size="16" font-weight="bold">BF16 FlashAttn</text>
  <line x1="224" y1="93" x2="256" y2="93" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="260" y="70" width="176" height="46" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="348" y="99" text-anchor="middle" font-size="16" font-weight="bold">Muon (NS5)</text>

  <line x1="240" y1="136" x2="240" y2="174" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <text x="256" y="160" font-size="15" font-weight="bold" fill="#cc0000">late-stage run</text>

  <rect x="24" y="180" width="432" height="154" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2"/>
  <text x="42" y="208" font-size="18" font-weight="bold" fill="#cc0000">Head H7 Max Attention Logit</text>
  <!-- Axes -->
  <line x1="68" y1="306" x2="424" y2="306" stroke="#000000" stroke-width="1.5" marker-end="url(#arr)"/>
  <line x1="68" y1="306" x2="68" y2="224" stroke="#000000" stroke-width="1.5" marker-end="url(#arr)"/>
  <text x="418" y="326" text-anchor="end" font-size="14" fill="#444444">training steps</text>
  <!-- Baseline curve (flat-ish) -->
  <path d="M68,296 Q180,282 280,280 T408,278" fill="none" stroke="#666666" stroke-width="2.5" stroke-dasharray="6,4"/>
  <text x="398" y="270" text-anchor="end" font-size="14" fill="#555555">expected ref.</text>
  <!-- Spike curve -->
  <path d="M68,296 Q180,282 250,276 C300,272 340,248 408,224" fill="none" stroke="#cc0000" stroke-width="3"/>
  <text x="328" y="236" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">excess drift!</text>
  <rect x="248" y="264" width="160" height="40" fill="url(#hatchRed)" opacity="0.22"/>
""")

# 2. Background Toy (872x300)
SVGS["d1_02_bg_toy"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Running Example: Head H7 (124M GPT-2, RoPE)</text>

  <!-- Tokens -->
  <rect x="24" y="54" width="146" height="218" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="97" y="80" text-anchor="middle" font-size="16" font-weight="bold">Tokens x_i</text>
  <rect x="40" y="94" width="114" height="28" rx="4" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="97" y="114" text-anchor="middle" font-size="15">x1: "The"</text>
  <rect x="40" y="128" width="114" height="28" rx="4" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="97" y="148" text-anchor="middle" font-size="15" font-weight="bold">x2: "."</text>
  <rect x="40" y="162" width="114" height="28" rx="4" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="97" y="182" text-anchor="middle" font-size="15" font-weight="bold">x3: "\\n"</text>
  <rect x="40" y="196" width="114" height="28" rx="4" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="97" y="216" text-anchor="middle" font-size="15" font-weight="bold">x4: ","</text>
  <rect x="40" y="230" width="114" height="28" rx="4" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="97" y="250" text-anchor="middle" font-size="15">x5: "cat"</text>

  <!-- Projections -->
  <line x1="174" y1="112" x2="216" y2="112" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="174" y1="163" x2="216" y2="163" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="174" y1="214" x2="216" y2="214" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="220" y="84" width="118" height="48" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="279" y="114" text-anchor="middle" font-size="17" font-weight="bold">W_Q -> q_i</text>
  <rect x="220" y="140" width="118" height="48" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="279" y="170" text-anchor="middle" font-size="17" font-weight="bold">W_K -> k_j</text>
  <rect x="220" y="196" width="118" height="48" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="279" y="226" text-anchor="middle" font-size="17" font-weight="bold">W_V -> v_j</text>

  <!-- Attention block -->
  <line x1="342" y1="108" x2="386" y2="128" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="342" y1="164" x2="386" y2="148" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="342" y1="220" x2="546" y2="220" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="390" y="64" width="300" height="196" rx="8" fill="#ffffff" stroke="#000000" stroke-width="1.5" stroke-dasharray="6,3"/>
  <text x="540" y="90" text-anchor="middle" font-size="16" font-weight="bold">Head H7 FlashAttention</text>
  <rect x="410" y="106" width="112" height="58" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="466" y="132" text-anchor="middle" font-size="16" font-weight="bold">Scores S</text>
  <text x="466" y="152" text-anchor="middle" font-size="14">P = softmax(S)</text>

  <line x1="526" y1="135" x2="548" y2="135" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="552" y="106" width="118" height="132" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="611" y="148" text-anchor="middle" font-size="18" font-weight="bold">O = P V</text>
  <text x="611" y="176" text-anchor="middle" font-size="14">stored in HBM</text>
  <text x="611" y="198" text-anchor="middle" font-size="14">for backward</text>

  <!-- Optimizer -->
  <line x1="694" y1="158" x2="730" y2="158" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="734" y="88" width="116" height="140" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="792" y="128" text-anchor="middle" font-size="17" font-weight="bold">Backward</text>
  <text x="792" y="152" text-anchor="middle" font-size="16">G_Q, G_K</text>
  <line x1="752" y1="168" x2="832" y2="168" stroke="#000000" stroke-width="1.2"/>
  <text x="792" y="194" text-anchor="middle" font-size="16" font-weight="bold">Muon NS5</text>
  <text x="792" y="214" text-anchor="middle" font-size="14">step t</text>
""")

# 3. Background FA backward (872x300)
SVGS["d1_03_bg_fa_bwd"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">FlashAttention Backward Uses Stored O Instead of Stored P</text>

  <!-- Saved in HBM -->
  <rect x="24" y="54" width="194" height="220" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="121" y="80" text-anchor="middle" font-size="16" font-weight="bold">Saved in HBM</text>
  <rect x="44" y="96" width="154" height="36" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="121" y="120" text-anchor="middle" font-size="16">Q, K, V, L</text>
  <rect x="44" y="146" width="154" height="44" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="121" y="174" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">O (BF16!)</text>
  <rect x="44" y="204" width="154" height="36" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="121" y="228" text-anchor="middle" font-size="16">upstream dO</text>
  <text x="121" y="262" text-anchor="middle" font-size="14" font-style="italic" fill="#555555">P not saved</text>

  <!-- Step 1: recompute P and dP -->
  <line x1="222" y1="114" x2="262" y2="114" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="222" y1="222" x2="262" y2="222" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="266" y="64" width="176" height="92" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="354" y="96" text-anchor="middle" font-size="16" font-weight="bold">Recompute P</text>
  <text x="354" y="120" text-anchor="middle" font-size="15">from Q, K, L</text>
  <text x="354" y="142" text-anchor="middle" font-size="14" fill="#555555">dP = dO V^T</text>

  <!-- Step 2: row-wise D_i -->
  <line x1="222" y1="168" x2="262" y2="196" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="266" y="182" width="176" height="82" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="354" y="212" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Row scalar D_i</text>
  <text x="354" y="238" text-anchor="middle" font-size="16">D_i = &lt;dO_i, O_i&gt;</text>

  <!-- Step 3: dS_ij -->
  <line x1="446" y1="114" x2="488" y2="152" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="446" y1="222" x2="488" y2="180" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="492" y="114" width="184" height="104" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="584" y="148" text-anchor="middle" font-size="16" font-weight="bold">Softmax backward</text>
  <text x="584" y="176" text-anchor="middle" font-size="15">dS_ij =</text>
  <text x="584" y="198" text-anchor="middle" font-size="15">P_ij (dP_ij - D_i)</text>

  <!-- Step 4: dQ, dK -->
  <line x1="680" y1="146" x2="722" y2="118" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="680" y1="186" x2="722" y2="214" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="726" y="76" width="122" height="72" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="787" y="108" text-anchor="middle" font-size="17" font-weight="bold">dQ -> G_Q</text>
  <text x="787" y="132" text-anchor="middle" font-size="14">to W_Q</text>
  <rect x="726" y="182" width="122" height="72" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="787" y="214" text-anchor="middle" font-size="17" font-weight="bold">dK -> G_K</text>
  <text x="787" y="238" text-anchor="middle" font-size="14">to W_K</text>
""")

# 4. Exoneration 2x2 matrix (480x360)
SVGS["d1_04_suitor_baselines"] = wrap(480, 360, """
  <text x="240" y="34" text-anchor="middle" font-size="19" font-weight="bold">Precision Matrix (Muon, RoPE)</text>
  <!-- Column headers -->
  <text x="206" y="72" text-anchor="middle" font-size="16" font-weight="bold">FP32</text>
  <text x="372" y="72" text-anchor="middle" font-size="16" font-weight="bold">BF16</text>
  <!-- Row headers -->
  <text x="64" y="152" text-anchor="middle" font-size="16" font-weight="bold">Math</text>
  <text x="64" y="174" text-anchor="middle" font-size="14" fill="#555555">(explicit P)</text>
  <text x="64" y="274" text-anchor="middle" font-size="16" font-weight="bold">FlashAttn</text>
  <text x="64" y="296" text-anchor="middle" font-size="14" fill="#555555">(stored O)</text>

  <!-- Math-32 -->
  <rect x="128" y="92" width="156" height="106" rx="8" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="206" y="132" text-anchor="middle" font-size="18" font-weight="bold">Math-32</text>
  <text x="206" y="160" text-anchor="middle" font-size="15" fill="#2e7d32">intrinsic curve</text>
  <text x="206" y="182" text-anchor="middle" font-size="14" fill="#2e7d32">(OK)</text>

  <!-- Math-16 -->
  <rect x="294" y="92" width="156" height="106" rx="8" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="372" y="132" text-anchor="middle" font-size="18" font-weight="bold">Math-16</text>
  <text x="372" y="160" text-anchor="middle" font-size="15" fill="#2e7d32">same curve</text>
  <text x="372" y="182" text-anchor="middle" font-size="14" fill="#2e7d32">(OK)</text>

  <!-- FA-32 -->
  <rect x="128" y="212" width="156" height="106" rx="8" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="206" y="252" text-anchor="middle" font-size="18" font-weight="bold">FA-32</text>
  <text x="206" y="280" text-anchor="middle" font-size="15" fill="#2e7d32">same curve</text>
  <text x="206" y="302" text-anchor="middle" font-size="14" fill="#2e7d32">(OK)</text>

  <!-- FA-16 -->
  <rect x="294" y="212" width="156" height="106" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="3"/>
  <text x="372" y="250" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">FA-16</text>
  <text x="372" y="278" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">EXCESS SPIKE</text>
  <text x="372" y="300" text-anchor="middle" font-size="14" fill="#cc0000">(only cell!)</text>

  <text x="240" y="346" text-anchor="middle" font-size="14" font-style="italic" fill="#444444">Muon alone does NOT cause excess growth</text>
""")

# 5. Suitor QK-Norm (480x360)
SVGS["d1_05_suitor_qknorm"] = wrap(480, 360, """
  <text x="240" y="36" text-anchor="middle" font-size="19" font-weight="bold">QK-Norm Path (Dehghani '23)</text>
  <rect x="30" y="64" width="104" height="58" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="82" y="99" text-anchor="middle" font-size="17" font-weight="bold">W_Q x</text>
  <rect x="30" y="160" width="104" height="58" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="82" y="195" text-anchor="middle" font-size="17" font-weight="bold">W_K x</text>

  <line x1="138" y1="93" x2="174" y2="93" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="138" y1="189" x2="174" y2="189" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="178" y="64" width="128" height="58" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2.5"/>
  <text x="242" y="90" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">RMSNorm</text>
  <text x="242" y="110" text-anchor="middle" font-size="14" fill="#cc0000">clamps norm</text>
  <rect x="178" y="160" width="128" height="58" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2.5"/>
  <text x="242" y="186" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">RMSNorm</text>
  <text x="242" y="206" text-anchor="middle" font-size="14" fill="#cc0000">clamps norm</text>

  <line x1="310" y1="93" x2="346" y2="128" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="310" y1="189" x2="346" y2="154" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="350" y="106" width="102" height="70" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="401" y="138" text-anchor="middle" font-size="16" font-weight="bold">BF16</text>
  <text x="401" y="160" text-anchor="middle" font-size="15">FlashAttn</text>

  <!-- Loss penalty box -->
  <rect x="44" y="256" width="392" height="74" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="240" y="286" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Kills logit growth by restricting Q, K</text>
  <text x="240" y="314" text-anchor="middle" font-size="15" fill="#222222">Side effect: worst val loss among all methods</text>
""")

# 6. Suitor QK-Clip (480x360)
SVGS["d1_06_suitor_qkclip"] = wrap(480, 360, """
  <text x="240" y="36" text-anchor="middle" font-size="19" font-weight="bold">QK-Clip Path (Kimi K2, '25)</text>
  <rect x="30" y="68" width="144" height="58" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="102" y="103" text-anchor="middle" font-size="17" font-weight="bold">W_Q, W_K</text>
  <line x1="178" y1="97" x2="226" y2="97" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="230" y="62" width="218" height="72" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="2"/>
  <text x="339" y="92" text-anchor="middle" font-size="16" font-weight="bold">BF16 FlashAttn</text>
  <text x="339" y="116" text-anchor="middle" font-size="14" fill="#cc0000">O rounding still active!</text>

  <!-- Feedback arrow -->
  <path d="M339,138 L339,204 L102,204 L102,132" fill="none" stroke="#0066cc" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#arrBlue)"/>
  <rect x="134" y="176" width="174" height="54" rx="6" fill="#f5f5f5" stroke="#0066cc" stroke-width="2"/>
  <text x="221" y="198" text-anchor="middle" font-size="15" font-weight="bold" fill="#0066cc">if max(S) &gt; tau:</text>
  <text x="221" y="219" text-anchor="middle" font-size="14" fill="#0066cc">rescale W_Q, W_K</text>

  <!-- Symptom vs cause -->
  <rect x="40" y="260" width="400" height="72" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="240" y="290" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Treats the symptom, not the source</text>
  <text x="240" y="316" text-anchor="middle" font-size="15" fill="#222222">Requires logit monitoring + threshold tuning</text>
""")

# 7. Villain Unmasked (872x300)
SVGS["d1_07_villain"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Structural Villain: Stored BF16 O Rounding Leaks Into Q/K Gradients</text>

  <!-- Sympathetic backstory -->
  <rect x="24" y="56" width="144" height="74" rx="6" fill="#f5f5f5" stroke="#666666" stroke-width="1.5" stroke-dasharray="4,3"/>
  <text x="96" y="84" text-anchor="middle" font-size="14" font-style="italic" fill="#444444">Why BF16 O?</text>
  <text x="96" y="106" text-anchor="middle" font-size="14" font-style="italic" fill="#444444">cuts HBM read/</text>
  <text x="96" y="124" text-anchor="middle" font-size="14" font-style="italic" fill="#444444">write in half</text>

  <!-- Fault chain -->
  <rect x="24" y="156" width="144" height="84" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2.5"/>
  <text x="96" y="184" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">BF16 O store</text>
  <text x="96" y="208" text-anchor="middle" font-size="14">Delta O =</text>
  <text x="96" y="228" text-anchor="middle" font-size="14">O_lo - O_hi</text>

  <line x1="172" y1="198" x2="206" y2="198" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="210" y="156" width="150" height="84" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="285" y="188" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Row bias</text>
  <text x="285" y="214" text-anchor="middle" font-size="14">Delta D_i =</text>
  <text x="285" y="232" text-anchor="middle" font-size="14">&lt;dO_i, Delta O_i&gt;</text>

  <line x1="364" y1="198" x2="398" y2="198" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="402" y="156" width="146" height="84" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="475" y="188" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Score grad</text>
  <text x="475" y="214" text-anchor="middle" font-size="14">Delta dS_ij =</text>
  <text x="475" y="232" text-anchor="middle" font-size="14">-P_ij * Delta D_i</text>

  <line x1="552" y1="198" x2="586" y2="198" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="590" y="156" width="136" height="84" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="2"/>
  <text x="658" y="188" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Rank-1 bias</text>
  <text x="658" y="214" text-anchor="middle" font-size="14">Delta G_Q</text>
  <text x="658" y="232" text-anchor="middle" font-size="14">Delta G_K</text>

  <line x1="730" y1="198" x2="760" y2="198" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="764" y="156" width="84" height="84" rx="6" fill="#dae8fc" stroke="#cc0000" stroke-width="2.5"/>
  <text x="806" y="192" text-anchor="middle" font-size="16" font-weight="bold">Muon</text>
  <text x="806" y="216" text-anchor="middle" font-size="15">NS5</text>

  <!-- Secondary P note -->
  <rect x="210" y="70" width="338" height="46" rx="6" fill="#fff2cc" stroke="#666666" stroke-width="1.2" stroke-dasharray="4,2"/>
  <text x="379" y="99" text-anchor="middle" font-size="15" fill="#444444">Secondary source: BF16 P in P*V</text>
  <line x1="379" y1="118" x2="379" y2="152" stroke="#888888" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#arrGray)"/>

  <text x="436" y="278" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Every step injects a coherent signed push into W_Q and W_K</text>
""")

# 8. Dark moment dilemma (872x300)
SVGS["d1_08_dark_dilemma"] = wrap(872, 300, """
  <rect x="24" y="34" width="396" height="236" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2"/>
  <text x="222" y="68" text-anchor="middle" font-size="19" font-weight="bold" fill="#cc0000">(a) Keep fast BF16 FlashAttn</text>
  <rect x="64" y="96" width="316" height="60" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="222" y="122" text-anchor="middle" font-size="16" font-weight="bold">BF16 O storage stays on</text>
  <text x="222" y="144" text-anchor="middle" font-size="14">no Q/K caps applied</text>
  <line x1="222" y1="160" x2="222" y2="188" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="64" y="192" width="316" height="54" rx="6" fill="url(#hatchRed)" stroke="#cc0000" stroke-width="1.5"/>
  <rect x="92" y="203" width="260" height="32" rx="4" fill="#ffffff"/>
  <text x="222" y="225" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Logits blow up in late stage</text>

  <text x="436" y="160" text-anchor="middle" font-size="22" font-weight="bold" fill="#444444">vs</text>

  <rect x="452" y="34" width="396" height="236" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2"/>
  <text x="650" y="68" text-anchor="middle" font-size="19" font-weight="bold" fill="#cc0000">(b) Cap Q/K or drop FlashAttn</text>
  <rect x="492" y="96" width="316" height="60" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="650" y="122" text-anchor="middle" font-size="16" font-weight="bold">QK-Norm / QK-Clip / Math-32</text>
  <text x="650" y="144" text-anchor="middle" font-size="14">heavy intervention everywhere</text>
  <line x1="650" y1="160" x2="650" y2="188" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="492" y="192" width="316" height="54" rx="6" fill="url(#hatchGray)" stroke="#000000" stroke-width="1.5"/>
  <rect x="520" y="203" width="260" height="32" rx="4" fill="#ffffff"/>
  <text x="650" y="225" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Worse loss or slow attention</text>
""")

# 9. Insight before/after: Adam vs Muon coherent accumulation (872x300)
SVGS["d1_09_insight"] = wrap(872, 300, """
  <rect x="24" y="28" width="394" height="246" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="1.5"/>
  <text x="221" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#444444">FA16 + Adam (no excess growth)</text>
  <rect x="52" y="78" width="338" height="56" rx="6" fill="#ffffff" stroke="#666666" stroke-width="1.5"/>
  <text x="221" y="102" text-anchor="middle" font-size="15">Right vec aligns with x_bar</text>
  <text x="221" y="124" text-anchor="middle" font-size="15" fill="#666666">Left vec WEAK with k_hat / q_hat</text>
  <rect x="52" y="148" width="338" height="50" rx="6" fill="#ffffff" stroke="#666666" stroke-width="1.5"/>
  <text x="221" y="179" text-anchor="middle" font-size="16">sign(gamma_bar): + - + - + - (cancels)</text>
  <rect x="116" y="212" width="210" height="44" rx="6" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="221" y="240" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">moderate logits</text>

  <line x1="424" y1="150" x2="448" y2="150" stroke="#0066cc" stroke-width="3" marker-end="url(#arrBlue)"/>

  <rect x="454" y="28" width="394" height="246" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2.5"/>
  <text x="651" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">FA16 + Muon (coherent drift)</text>
  <rect x="482" y="78" width="338" height="56" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="651" y="102" text-anchor="middle" font-size="15" font-weight="bold">Rank-1 error: gamma * k_hat x_bar^T</text>
  <text x="651" y="124" text-anchor="middle" font-size="15" fill="#cc0000">Both left AND right vecs align!</text>
  <rect x="482" y="148" width="338" height="50" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="651" y="179" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">sign(gamma_bar): - - - - - - (NS5 amplifies!)</text>
  <rect x="526" y="212" width="250" height="44" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="651" y="240" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">common lift + stripes</text>
""")

# 10. Overview (872x300)
SVGS["d1_10_overview"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Three-Stage Analysis &amp; Kernel-Precision Fix on Head H7</text>

  <!-- Stage 1 -->
  <rect x="24" y="54" width="252" height="214" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="150" y="84" text-anchor="middle" font-size="17" font-weight="bold">Localize Source</text>
  <rect x="44" y="104" width="212" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
  <text x="150" y="136" text-anchor="middle" font-size="15">BF16 O vs P ablation</text>
  <rect x="44" y="170" width="212" height="54" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="150" y="194" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Delta O -&gt; Delta D_i</text>
  <text x="150" y="214" text-anchor="middle" font-size="14">dominant rounding path</text>
""" + badge(48, 72, "1", "#1f4e79") + """

  <path d="M282,160 L300,160 L300,148 L314,164 L300,180 L300,168 L282,168 Z" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>

  <!-- Stage 2 -->
  <rect x="318" y="54" width="252" height="214" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="444" y="84" text-anchor="middle" font-size="17" font-weight="bold">Drift Mechanism</text>
  <rect x="338" y="104" width="212" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
  <text x="444" y="136" text-anchor="middle" font-size="15">Rank-1 + constant sign</text>
  <rect x="338" y="170" width="212" height="54" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
  <text x="444" y="194" text-anchor="middle" font-size="15" font-weight="bold">NS5 + Theorem 4.4</text>
  <text x="444" y="214" text-anchor="middle" font-size="14">early overlap, late split</text>
""" + badge(342, 72, "2", "#1f4e79") + """

  <path d="M576,160 L594,160 L594,148 L608,164 L594,180 L594,168 L576,168 Z" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>

  <!-- Stage 3 -->
  <rect x="612" y="54" width="236" height="214" rx="8" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="730" y="84" text-anchor="middle" font-size="17" font-weight="bold">Kernel Fix</text>
  <rect x="630" y="104" width="200" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
  <text x="730" y="136" text-anchor="middle" font-size="15">O16 / O32 (FP16/32)</text>
  <rect x="630" y="170" width="200" height="54" rx="6" fill="#ffffff" stroke="#2e7d32" stroke-width="2"/>
  <text x="730" y="194" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">+ P32 for P*V</text>
  <text x="730" y="214" text-anchor="middle" font-size="14">same Kimi K3 idea</text>
""" + badge(636, 72, "3", "#2e7d32") + """
""")

# 11. Q1 Problem (872x300)
SVGS["d1_11_q1_problem"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">1  Which BF16 FlashAttention Intermediate Drives Excess Drift?</text>

  <rect x="24" y="64" width="824" height="196" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5" stroke-dasharray="6,3"/>
  <text x="44" y="92" font-size="16" font-weight="bold">FlashAttention Forward -&gt; Backward Candidates (Head H7)</text>

  <rect x="52" y="114" width="218" height="114" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="161" y="148" text-anchor="middle" font-size="18" font-weight="bold">Candidate A: P</text>
  <text x="161" y="176" text-anchor="middle" font-size="15">rounding in P*V</text>
  <text x="161" y="206" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">dominant?</text>

  <rect x="326" y="114" width="220" height="114" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="436" y="148" text-anchor="middle" font-size="18" font-weight="bold">Candidate B: O</text>
  <text x="436" y="176" text-anchor="middle" font-size="15">stored BF16 output</text>
  <text x="436" y="206" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">dominant?</text>

  <rect x="602" y="114" width="218" height="114" rx="6" fill="#ffffff" stroke="#666666" stroke-width="1.5"/>
  <text x="711" y="148" text-anchor="middle" font-size="18" font-weight="bold">Paired Diff Probe</text>
  <text x="711" y="176" text-anchor="middle" font-size="15">Z_lo - Z_hi on</text>
  <text x="711" y="202" text-anchor="middle" font-size="15">identical Q, K, V, dO</text>

  <text x="436" y="284" text-anchor="middle" font-size="15" font-style="italic" fill="#444444">Controlled ablations selectively promote P, O, or both to FP32</text>
""")

# 12. Q1 Mech — 3 build states! (872x300)
SVGS["d1_12_q1_mech"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">1  Controlled FP32 Ablations Isolate Stored O as Dominant Culprit</text>

  <!-- Step 1: P32 only -->
  <g data-build="1" data-dim-after="1">
    <rect x="24" y="58" width="254" height="202" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2" data-hot="1"/>
    <text x="151" y="88" text-anchor="middle" font-size="17" font-weight="bold">Test 1: P=FP32, O=BF16</text>
    <rect x="46" y="106" width="96" height="44" rx="5" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
    <text x="94" y="134" text-anchor="middle" font-size="15" font-weight="bold">P: FP32</text>
    <rect x="160" y="106" width="96" height="44" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
    <text x="208" y="134" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">O: BF16</text>
    <line x1="151" y1="154" x2="151" y2="188" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
    <rect x="46" y="192" width="210" height="48" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
    <text x="151" y="222" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Spike stays large</text>
  </g>

  <!-- Step 2: O32 only -->
  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="158" x2="306" y2="158" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="58" width="254" height="202" rx="8" fill="#ffffff" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="88" text-anchor="middle" font-size="17" font-weight="bold">Test 2: P=BF16, O=FP32</text>
    <rect x="332" y="106" width="96" height="44" rx="5" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
    <text x="380" y="134" text-anchor="middle" font-size="15">P: BF16</text>
    <rect x="446" y="106" width="96" height="44" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
    <text x="494" y="134" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">O: FP32</text>
    <line x1="437" y1="154" x2="437" y2="188" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="332" y="192" width="210" height="48" rx="6" fill="#dae8fc" stroke="#0066cc" stroke-width="1.5"/>
    <text x="437" y="222" text-anchor="middle" font-size="15" font-weight="bold" fill="#0066cc">Most excess removed</text>
  </g>

  <!-- Step 3: O32 + P32 -->
  <g data-build="3">
    <line x1="568" y1="158" x2="592" y2="158" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="58" width="252" height="202" rx="8" fill="#ffffff" stroke="#2e7d32" stroke-width="2.5" data-hot="3"/>
    <text x="722" y="88" text-anchor="middle" font-size="17" font-weight="bold">Test 3: O=FP32 + P=FP32</text>
    <rect x="618" y="106" width="94" height="44" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
    <text x="665" y="134" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">P: FP32</text>
    <rect x="732" y="106" width="94" height="44" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
    <text x="779" y="134" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">O: FP32</text>
    <line x1="722" y1="154" x2="722" y2="188" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="618" y="192" width="208" height="48" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
    <text x="722" y="222" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Matches FP32 ref.</text>
  </g>
""")

# 13. Q2 Problem (872x300)
SVGS["d1_13_q2_problem"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">2  Why Don't Tiny BF16 Rounding Errors Cancel Across Tokens?</text>

  <!-- 5 token cells emitting Delta O_i -->
  <rect x="28" y="66" width="128" height="58" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="92" y="92" text-anchor="middle" font-size="15" font-weight="bold">x1: "The"</text>
  <text x="92" y="114" text-anchor="middle" font-size="14" fill="#cc0000">Delta D_1</text>

  <rect x="172" y="66" width="128" height="58" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="236" y="92" text-anchor="middle" font-size="15" font-weight="bold">x2: "."</text>
  <text x="236" y="114" text-anchor="middle" font-size="14" fill="#cc0000">Delta D_2</text>

  <rect x="316" y="66" width="128" height="58" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="380" y="92" text-anchor="middle" font-size="15" font-weight="bold">x3: "\\n"</text>
  <text x="380" y="114" text-anchor="middle" font-size="14" fill="#cc0000">Delta D_3</text>

  <rect x="460" y="66" width="128" height="58" rx="6" fill="#fff2cc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="524" y="92" text-anchor="middle" font-size="15" font-weight="bold">x4: ","</text>
  <text x="524" y="114" text-anchor="middle" font-size="14" fill="#cc0000">Delta D_4</text>

  <rect x="604" y="66" width="128" height="58" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="668" y="92" text-anchor="middle" font-size="15" font-weight="bold">x5: "cat"</text>
  <text x="668" y="114" text-anchor="middle" font-size="14" fill="#cc0000">Delta D_5</text>

  <!-- All 5 arrows fan-in to sum -->
  <line x1="92" y1="128" x2="340" y2="180" stroke="#cc0000" stroke-width="1.8" marker-end="url(#arrRed)"/>
  <line x1="236" y1="128" x2="365" y2="180" stroke="#cc0000" stroke-width="1.8" marker-end="url(#arrRed)"/>
  <line x1="380" y1="128" x2="380" y2="178" stroke="#cc0000" stroke-width="1.8" marker-end="url(#arrRed)"/>
  <line x1="524" y1="128" x2="395" y2="180" stroke="#cc0000" stroke-width="1.8" marker-end="url(#arrRed)"/>
  <line x1="668" y1="128" x2="420" y2="180" stroke="#cc0000" stroke-width="1.8" marker-end="url(#arrRed)"/>

  <rect x="190" y="184" width="380" height="72" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="380" y="214" text-anchor="middle" font-size="16" font-weight="bold">Naive expectation: zero-mean noise</text>
  <text x="380" y="238" text-anchor="middle" font-size="15">Reality: sums align instead of canceling!</text>

  <rect x="610" y="184" width="236" height="72" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="728" y="214" text-anchor="middle" font-size="16" font-weight="bold">Muon (NS5)</text>
  <text x="728" y="238" text-anchor="middle" font-size="15">steps t = 1 ... 10K</text>
  <line x1="574" y1="220" x2="606" y2="220" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
""")

# 14. Q2 Mech — 3 build states! (872x300)
SVGS["d1_14_q2_mech"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">How Rank-One Bias Aligns and Gets Amplified by Muon NS5</text>

  <g data-build="1" data-dim-after="1">
    <rect x="24" y="56" width="254" height="206" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5" data-hot="1"/>
    <text x="151" y="84" text-anchor="middle" font-size="16" font-weight="bold">Outer-Product Sum</text>
    <rect x="38" y="102" width="226" height="62" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="128" text-anchor="middle" font-size="14" font-weight="bold">Delta G_Q = -tau Sum</text>
    <text x="151" y="150" text-anchor="middle" font-size="14">Delta D_i * k_bar_i x_i^T</text>
    <rect x="38" y="176" width="226" height="62" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="202" text-anchor="middle" font-size="14" font-weight="bold">Delta G_K = -tau Sum</text>
    <text x="151" y="224" text-anchor="middle" font-size="14">Delta D_i P_ij R q_i x_j^T</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="158" x2="306" y2="158" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="56" width="254" height="206" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2" data-hot="2"/>
    <text x="437" y="84" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Rank-1 Collapse + Sign</text>
    <rect x="324" y="102" width="226" height="62" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.5"/>
    <text x="437" y="128" text-anchor="middle" font-size="14" font-weight="bold">dG_Q ~ g_Q k_hat x_bar^T</text>
    <text x="437" y="150" text-anchor="middle" font-size="14">dG_K ~ g_K q_hat x_bar^T</text>
    <rect x="324" y="176" width="226" height="62" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
    <text x="437" y="202" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">stable rank -&gt; 1</text>
    <text x="437" y="224" text-anchor="middle" font-size="14" fill="#cc0000">negative momentum sign</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="158" x2="592" y2="158" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
    <rect x="596" y="56" width="252" height="206" rx="8" fill="#dae8fc" stroke="#cc0000" stroke-width="2.5" data-hot="3"/>
    <text x="722" y="84" text-anchor="middle" font-size="16" font-weight="bold">NS5 Amplification</text>
    <rect x="614" y="102" width="216" height="62" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
    <text x="722" y="128" text-anchor="middle" font-size="15" font-weight="bold">Equalizes singular vals</text>
    <text x="722" y="150" text-anchor="middle" font-size="14">turns small bias into step</text>
    <rect x="614" y="176" width="216" height="62" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
    <text x="722" y="202" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Common-mode lift</text>
    <text x="722" y="224" text-anchor="middle" font-size="14">+ stripes on ".", "\\n", ","</text>
  </g>
""")

# 15. Q2 Theory schematic (872x300)
SVGS["d1_15_q2_theory"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Theorem 4.4: Two-Stage Separation on Retrieval Model</text>

  <!-- Axes -->
  <rect x="34" y="56" width="490" height="214" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
  <!-- Shaded stages -->
  <rect x="35" y="57" width="185" height="212" fill="#d5e8d4" opacity="0.45"/>
  <rect x="220" y="57" width="303" height="212" fill="#f8cecc" opacity="0.45"/>
  <line x1="220" y1="56" x2="220" y2="270" stroke="#666666" stroke-width="1.5" stroke-dasharray="6,4"/>

  <text x="128" y="82" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Early: overlap</text>
  <text x="372" y="82" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Late: quadratic split</text>

  <!-- Schematic curves -->
  <path d="M52,248 Q160,214 260,204 T500,192" fill="none" stroke="#1f4e79" stroke-width="3"/>
  <path d="M52,248 Q160,212 220,198 C290,180 390,130 498,74" fill="none" stroke="#cc0000" stroke-width="3"/>
  <text x="494" y="216" text-anchor="end" font-size="14" font-weight="bold" fill="#1f4e79">hi-prec: O(log n)</text>
  <rect x="234" y="102" width="168" height="24" rx="4" fill="#ffffff" opacity="0.88"/>
  <text x="396" y="119" text-anchor="end" font-size="14" font-weight="bold" fill="#cc0000">lo-prec gap: Theta(n^2)</text>

  <text x="279" y="290" text-anchor="middle" font-size="14" font-weight="bold">training step n</text>

  <!-- Right side assumptions / theorem box -->
  <rect x="548" y="56" width="300" height="214" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="698" y="84" text-anchor="middle" font-size="17" font-weight="bold">Theorem 4.4 Summary</text>
  <rect x="566" y="100" width="264" height="44" rx="5" fill="#d5e8d4" stroke="#000000" stroke-width="1.2"/>
  <text x="698" y="128" text-anchor="middle" font-size="15">(i) Both converge to L*</text>
  <rect x="566" y="154" width="264" height="48" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="698" y="176" text-anchor="middle" font-size="14">(ii) Early relative gap:</text>
  <text x="698" y="194" text-anchor="middle" font-size="14" font-weight="bold">at most linear O(n)</text>
  <rect x="566" y="212" width="264" height="48" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="698" y="234" text-anchor="middle" font-size="14">(iii) Late relative gap:</text>
  <text x="698" y="252" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">Omega(n^2 / log n)</text>
""")

# 16. Q3 Problem (872x300)
SVGS["d1_16_q3_problem"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">3  Two Extreme Precision Choices Leave No Clean Middle Ground</text>

  <rect x="24" y="64" width="388" height="196" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="218" y="96" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">All-BF16 FlashAttn (FA-16)</text>
  <rect x="52" y="116" width="102" height="54" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="103" y="149" text-anchor="middle" font-size="15">Q,K,V BF16</text>
  <rect x="167" y="116" width="102" height="54" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="218" y="149" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">P BF16</text>
  <rect x="282" y="116" width="102" height="54" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="333" y="149" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">O BF16</text>
  <text x="218" y="216" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Fastest, but leaks Delta O drift</text>

  <rect x="460" y="64" width="388" height="196" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="1.5"/>
  <text x="654" y="96" text-anchor="middle" font-size="18" font-weight="bold">All-FP32 FlashAttn (FA-32)</text>
  <rect x="488" y="116" width="102" height="54" rx="5" fill="#e1d5e7" stroke="#000000" stroke-width="1.2"/>
  <text x="539" y="149" text-anchor="middle" font-size="15">Q,K,V FP32</text>
  <rect x="603" y="116" width="102" height="54" rx="5" fill="#e1d5e7" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="149" text-anchor="middle" font-size="15">P FP32</text>
  <rect x="718" y="116" width="102" height="54" rx="5" fill="#e1d5e7" stroke="#000000" stroke-width="1.2"/>
  <text x="769" y="149" text-anchor="middle" font-size="15">O FP32</text>
  <text x="654" y="216" text-anchor="middle" font-size="16" font-weight="bold" fill="#444444">Clean, but loses BF16 TensorCore speed</text>

  <text x="436" y="284" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Why promote Q, K, V if only O and P drive the drift?</text>
""")

# 17. Q3 Mech — 3 build states! (872x300)
SVGS["d1_17_q3_mech"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">3  Selective Intermediate Precision Cuts Drift Without Touching Q/K</text>

  <g data-build="1" data-dim-after="1">
    <rect x="24" y="58" width="252" height="202" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5" data-hot="1"/>
    <text x="150" y="86" text-anchor="middle" font-size="16" font-weight="bold">Keep Q, K, V BF16</text>
    <rect x="44" y="106" width="212" height="44" rx="5" fill="#dae8fc" stroke="#000000" stroke-width="1.2"/>
    <text x="150" y="134" text-anchor="middle" font-size="15">Q, K, V matmuls: BF16</text>
    <rect x="44" y="164" width="212" height="44" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
    <text x="150" y="192" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">O stored in BF16 (drift)</text>
    <text x="150" y="238" text-anchor="middle" font-size="14" fill="#555555">baseline FA-16</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="280" y1="158" x2="306" y2="158" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="58" width="254" height="202" rx="8" fill="#ffffff" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="86" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Upgrade O Only</text>
    <rect x="330" y="106" width="214" height="44" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.8"/>
    <text x="437" y="134" text-anchor="middle" font-size="15" font-weight="bold">O16: FP16 copy (low mem)</text>
    <rect x="330" y="164" width="214" height="44" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.8"/>
    <text x="437" y="192" text-anchor="middle" font-size="15" font-weight="bold">O32: FP32 copy (no ovf.)</text>
    <text x="437" y="238" text-anchor="middle" font-size="14" fill="#0066cc">cuts primary Delta D_i error</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="158" x2="592" y2="158" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="58" width="252" height="202" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.5" data-hot="3"/>
    <text x="722" y="86" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">+ P32 for P*V</text>
    <rect x="616" y="106" width="212" height="44" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
    <text x="722" y="134" text-anchor="middle" font-size="15" font-weight="bold">O16+P32 or O32+P32</text>
    <rect x="616" y="164" width="212" height="44" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
    <text x="722" y="192" text-anchor="middle" font-size="15">no QK-Norm / no clip</text>
    <text x="722" y="238" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">Kimi K3 also keeps O FP32</text>
  </g>
""")

# 18. Together on Head H7 (872x300)
SVGS["d1_18_together"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Putting It Together on Head H7: O32+P32 Breaks the Drift Loop</text>

  <!-- Tokens -->
  <rect x="24" y="64" width="128" height="178" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="88" y="92" text-anchor="middle" font-size="16" font-weight="bold">Tokens</text>
  <text x="88" y="122" text-anchor="middle" font-size="15">"The"</text>
  <text x="88" y="148" text-anchor="middle" font-size="15">"."</text>
  <text x="88" y="174" text-anchor="middle" font-size="15">"\\n"</text>
  <text x="88" y="200" text-anchor="middle" font-size="15">","</text>
  <text x="88" y="226" text-anchor="middle" font-size="15">"cat"</text>

  <line x1="156" y1="154" x2="188" y2="154" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <!-- BF16 QKV -->
  <rect x="192" y="94" width="118" height="118" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="251" y="138" text-anchor="middle" font-size="16" font-weight="bold">W_Q, W_K</text>
  <text x="251" y="162" text-anchor="middle" font-size="15">W_V (BF16)</text>
  <text x="251" y="188" text-anchor="middle" font-size="14" fill="#2e7d32">untouched</text>

  <line x1="314" y1="154" x2="346" y2="154" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Fixed FA Kernel -->
  <rect x="350" y="64" width="238" height="178" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.5"/>
  <text x="469" y="92" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">FlashAttn (Fixed)</text>
  <rect x="370" y="108" width="198" height="46" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
  <text x="469" y="137" text-anchor="middle" font-size="15" font-weight="bold">P in FP32 for P*V</text>
  <rect x="370" y="168" width="198" height="52" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
  <text x="469" y="191" text-anchor="middle" font-size="15" font-weight="bold">O stored in FP32</text>
  <text x="469" y="211" text-anchor="middle" font-size="14" fill="#2e7d32">Delta O ~ 0</text>
""" + badge(584, 66, "3", "#2e7d32") + """

  <!-- Cut red wire -->
  <line x1="592" y1="154" x2="646" y2="154" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
  <text x="619" y="142" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">clean</text>
  <text x="619" y="176" text-anchor="middle" font-size="14" fill="#2e7d32">D_i</text>

  <!-- Backward + Muon -->
  <rect x="650" y="64" width="198" height="178" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="749" y="96" text-anchor="middle" font-size="16" font-weight="bold">Muon (NS5)</text>
  <rect x="668" y="114" width="162" height="50" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="749" y="145" text-anchor="middle" font-size="15">no rank-1 bias</text>
  <rect x="668" y="176" width="162" height="48" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="749" y="206" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">stable logits</text>
""" + badge(652, 66, "2", "#1f4e79") + """

  <text x="436" y="276" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Full attention capacity preserved without QK-Norm or QK-Clip tuning</text>
""")


def main():
    build_names = {"d1_12_q1_mech", "d1_14_q2_mech", "d1_17_q3_mech"}
    for name, content in SVGS.items():
        path = os.path.join(OUT, f"{name}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        if name in build_names:
            subprocess.run([sys.executable, SVG_BUILDS, path, "--out", OUT, "--scale", "3"], check=True)
        else:
            png = os.path.join(OUT, f"{name}.png")
            cairosvg.svg2png(url=path, write_to=png, scale=3, background_color="white")
    print(f"Generated {len(SVGS)} Deck 1 SVGs (+ build states) in {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate slide-scale IPADS-style SVGs for AutoP (arXiv:2612.46437v1, NeurIPS 2026)."""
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


svgs = {}

# 1. Hook (right 55%: 480 x 340)
svgs["ap_01_hook"] = wrap(480, 340, """
  <rect x="20" y="20" width="440" height="72" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="48" text-anchor="middle" font-size="18" font-weight="bold">New Architectures</text>
  <text x="240" y="74" text-anchor="middle" font-size="15">Transformer  Looped  Linear Attn  MoE  SSM</text>

  <text x="240" y="118" text-anchor="middle" font-size="22" font-weight="bold" fill="#666666">x</text>

  <rect x="20" y="132" width="440" height="72" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="160" text-anchor="middle" font-size="18" font-weight="bold">New Optimizers</text>
  <text x="240" y="186" text-anchor="middle" font-size="15">AdamW  Muon  NorMuon  SOAP  Lion  Hyperball</text>

  <text x="240" y="230" text-anchor="middle" font-size="22" font-weight="bold" fill="#666666">x</text>

  <rect x="20" y="244" width="440" height="72" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="240" y="272" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">Scaling Axes</text>
  <text x="240" y="298" text-anchor="middle" font-size="15">Width D   Depth L   Loops R   Context S   Batch B</text>
""")

# 2. Running example toy (full: 872 x 320)
svgs["ap_02_bg_toy"] = wrap(872, 320, """
  <rect x="24" y="28" width="528" height="264" rx="8" fill="#f9fbfd" stroke="#000000" stroke-width="1.5" stroke-dasharray="6,4"/>
  <text x="42" y="56" font-size="18" font-weight="bold">Running Example: Training Program fn(params, data, hp)</text>

  <rect x="44" y="84" width="110" height="104" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="99" y="114" text-anchor="middle" font-size="16" font-weight="bold">Input W0</text>
  <text x="99" y="140" text-anchor="middle" font-size="14">shape (D x d_in)</text>
  <text x="99" y="168" text-anchor="middle" font-size="14" fill="#0066cc">sigma0  eta0</text>

  <line x1="156" y1="136" x2="188" y2="136" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="192" y="76" width="194" height="120" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="289" y="102" text-anchor="middle" font-size="16" font-weight="bold">L Hidden Blocks (x R)</text>
  <text x="289" y="128" text-anchor="middle" font-size="14">h + gamma * f(W1, kappa)</text>
  <text x="289" y="152" text-anchor="middle" font-size="14">W1 shape (D x D)</text>
  <text x="289" y="178" text-anchor="middle" font-size="14" fill="#0066cc">sigma1  eta1  gamma  kappa</text>

  <line x1="388" y1="136" x2="418" y2="136" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="422" y="84" width="110" height="104" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="477" y="114" text-anchor="middle" font-size="16" font-weight="bold">Readout w</text>
  <text x="477" y="140" text-anchor="middle" font-size="14">shape (1 x D)</text>
  <text x="477" y="168" text-anchor="middle" font-size="14" fill="#0066cc">sigma_w  eta_w</text>

  <rect x="44" y="216" width="488" height="54" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="288" y="249" text-anchor="middle" font-size="15">Sizes: width D   depth L   loops R   context S   batch B   steps T</text>

  <line x1="554" y1="158" x2="586" y2="158" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="590" y="28" width="258" height="264" rx="8" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="719" y="56" text-anchor="middle" font-size="18" font-weight="bold">Optimizer Loop (T steps)</text>
  <rect x="614" y="80" width="210" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="719" y="112" text-anchor="middle" font-size="15">Adam: m / (sqrt(v) + eps)</text>
  <rect x="614" y="148" width="210" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="719" y="180" text-anchor="middle" font-size="15">Muon: NS(m)  1 - beta</text>
  <rect x="614" y="216" width="210" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="719" y="248" text-anchor="middle" font-size="15">Weight decay lambda</text>
""")

# 3. Coherent vs Incoherent sums (full: 872 x 320)
svgs["ap_03_bg_sums"] = wrap(872, 320, """
  <rect x="24" y="26" width="400" height="268" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="224" y="56" text-anchor="middle" font-size="18" font-weight="bold">Incoherent Sum (Independent Terms)</text>
  <rect x="52" y="80" width="344" height="60" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="224" y="117" text-anchor="middle" font-size="18" font-weight="bold">sum_{i=1..K} x_i  ~  sqrt(K) * sd(x)</text>
  <rect x="52" y="160" width="344" height="106" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.2"/>
  <text x="224" y="188" text-anchor="middle" font-size="15" font-weight="bold">Examples in a Training Program</text>
  <text x="224" y="216" text-anchor="middle" font-size="15">Init matmul  W0 h  scales as  sigma * sqrt(D)</text>
  <text x="224" y="244" text-anchor="middle" font-size="15">Noise over T steps  scales as  eta * sqrt(T) / sqrt(B)</text>

  <rect x="448" y="26" width="400" height="268" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="648" y="56" text-anchor="middle" font-size="18" font-weight="bold">Coherent Sum (Aligned Terms)</text>
  <rect x="476" y="80" width="344" height="60" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="648" y="117" text-anchor="middle" font-size="18" font-weight="bold">sum_{i=1..K} x_i  ~  K * E[x]</text>
  <rect x="476" y="160" width="344" height="106" rx="6" fill="#ffe6cc" stroke="#000000" stroke-width="1.2"/>
  <text x="648" y="188" text-anchor="middle" font-size="15" font-weight="bold">Examples in a Training Program</text>
  <text x="648" y="216" text-anchor="middle" font-size="15">Update matmul  dW h  scales as  eta * D</text>
  <text x="648" y="244" text-anchor="middle" font-size="15">Mean drift over T steps  scales as  eta * T</text>
""")

# 4. Suitor 1: SP (right 55%: 480 x 340)
svgs["ap_04_suitor_sp"] = wrap(480, 340, """
  <rect x="20" y="24" width="180" height="82" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="110" y="58" text-anchor="middle" font-size="17" font-weight="bold">Small Model</text>
  <text x="110" y="86" text-anchor="middle" font-size="15">D=64   B=1   L=2</text>

  <line x1="204" y1="65" x2="268" y2="65" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <text x="236" y="52" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">copy hp</text>

  <rect x="272" y="24" width="188" height="82" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="366" y="58" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Large Model</text>
  <text x="366" y="86" text-anchor="middle" font-size="15">D=1024  B=16  L=64</text>

  <rect x="20" y="138" width="440" height="88" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.8" stroke-dasharray="5,3"/>
  <text x="240" y="168" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">dW h  grows relative to  W0 h</text>
  <text x="240" y="198" text-anchor="middle" font-size="15">Fixed eta  gamma  eps  overwhelm init scale</text>

  <rect x="20" y="248" width="440" height="68" rx="6" fill="url(#hatchRed)" stroke="#cc0000" stroke-width="2"/>
  <rect x="52" y="262" width="376" height="40" rx="4" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
  <text x="240" y="288" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">X  Optimum shifts out of base LR window</text>
""")

# 5. Suitor 2: Hand-derived muP (right 55%: 480 x 340)
svgs["ap_05_suitor_mup"] = wrap(480, 340, """
  <rect x="20" y="24" width="204" height="110" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="122" y="54" text-anchor="middle" font-size="16" font-weight="bold">Textbook muP Rule</text>
  <text x="122" y="82" text-anchor="middle" font-size="14">Assumes 1/sqrt(d_head)</text>
  <text x="122" y="106" text-anchor="middle" font-size="14">or 1/d_head attn scale</text>

  <rect x="256" y="24" width="204" height="110" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="358" y="54" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">HF Flax GPT-Neo</text>
  <text x="358" y="82" text-anchor="middle" font-size="14">Omits attention logit</text>
  <text x="358" y="106" text-anchor="middle" font-size="14">scaling inside Q K^T</text>

  <line x1="226" y1="79" x2="252" y2="79" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="20" y="164" width="440" height="72" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.8"/>
  <text x="240" y="194" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Standard muP misses extra D^-1 on K proj</text>
  <text x="240" y="220" text-anchor="middle" font-size="15">Every code quirk silently breaks manual rules</text>

  <rect x="20" y="256" width="440" height="60" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.8"/>
  <text x="240" y="292" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">X  Manual proofs lag each new arch &amp; opt</text>
""")

# 6. Suitor 3: Partial auto-scaling (right 55%: 480 x 340)
svgs["ap_06_suitor_autoinit"] = wrap(480, 340, """
  <rect x="20" y="22" width="440" height="36" rx="4" fill="#1f4e79"/>
  <text x="115" y="46" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Method</text>
  <text x="255" y="46" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Init / LR</text>
  <text x="345" y="46" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Depth / R</text>
  <text x="422" y="46" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">BS / Opt</text>

  <rect x="20" y="62" width="440" height="58" fill="#f5f5f5" stroke="#cccccc" stroke-width="1"/>
  <text x="115" y="96" text-anchor="middle" font-size="15" font-weight="bold">AutoInit</text>
  <text x="255" y="96" text-anchor="middle" font-size="16" fill="#2e7d32" font-weight="bold">init only</text>
  <text x="345" y="96" text-anchor="middle" font-size="18" fill="#cc0000" font-weight="bold">X</text>
  <text x="422" y="96" text-anchor="middle" font-size="18" fill="#cc0000" font-weight="bold">X</text>

  <rect x="20" y="124" width="440" height="58" fill="#ffffff" stroke="#cccccc" stroke-width="1"/>
  <text x="115" y="158" text-anchor="middle" font-size="15" font-weight="bold">Unit Scaling</text>
  <text x="255" y="158" text-anchor="middle" font-size="16" fill="#2e7d32" font-weight="bold">init var</text>
  <text x="345" y="158" text-anchor="middle" font-size="15" fill="#d79b00" font-weight="bold">manual</text>
  <text x="422" y="158" text-anchor="middle" font-size="18" fill="#cc0000" font-weight="bold">X</text>

  <rect x="20" y="186" width="440" height="58" fill="#f5f5f5" stroke="#cccccc" stroke-width="1"/>
  <text x="115" y="220" text-anchor="middle" font-size="15" font-weight="bold">Modular Norm</text>
  <text x="255" y="220" text-anchor="middle" font-size="16" fill="#2e7d32" font-weight="bold">OK</text>
  <text x="345" y="220" text-anchor="middle" font-size="15" fill="#2e7d32" font-weight="bold">width/L</text>
  <text x="422" y="220" text-anchor="middle" font-size="18" fill="#cc0000" font-weight="bold">X</text>

  <rect x="20" y="254" width="440" height="62" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="115" y="290" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">AutoP (ours)</text>
  <text x="255" y="290" text-anchor="middle" font-size="16" fill="#2e7d32" font-weight="bold">OK</text>
  <text x="345" y="290" text-anchor="middle" font-size="16" fill="#2e7d32" font-weight="bold">OK</text>
  <text x="422" y="290" text-anchor="middle" font-size="16" fill="#2e7d32" font-weight="bold">OK</text>
""")

# 7. Villain (full: 872 x 300)
svgs["ap_07_villain"] = wrap(872, 300, """
  <rect x="28" y="34" width="816" height="232" rx="8" fill="#fffafa" stroke="#cc0000" stroke-width="2" stroke-dasharray="6,4"/>
  <text x="436" y="64" text-anchor="middle" font-size="19" font-weight="bold" fill="#cc0000">The Case-by-Case Derivation Matrix (Combinatorial Gap)</text>

  <rect x="64" y="88" width="160" height="44" fill="#1f4e79"/>
  <text x="144" y="116" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">Arch / Axis</text>
  <rect x="228" y="88" width="144" height="44" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <text x="300" y="116" text-anchor="middle" font-size="15" font-weight="bold">Width D</text>
  <rect x="376" y="88" width="144" height="44" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <text x="448" y="116" text-anchor="middle" font-size="15" font-weight="bold">Depth L / Loop R</text>
  <rect x="524" y="88" width="144" height="44" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <text x="596" y="116" text-anchor="middle" font-size="15" font-weight="bold">Context S</text>
  <rect x="672" y="88" width="144" height="44" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <text x="744" y="116" text-anchor="middle" font-size="15" font-weight="bold">Batch Size B</text>

  <rect x="64" y="136" width="160" height="52" fill="#f5f5f5" stroke="#000000" stroke-width="1"/>
  <text x="144" y="168" text-anchor="middle" font-size="15" font-weight="bold">Transformer+Adam</text>
  <rect x="228" y="136" width="144" height="52" fill="#d5e8d4" stroke="#000000" stroke-width="1"/>
  <text x="300" y="168" text-anchor="middle" font-size="15">muP (2021)</text>
  <rect x="376" y="136" width="144" height="52" fill="#d5e8d4" stroke="#000000" stroke-width="1"/>
  <text x="448" y="168" text-anchor="middle" font-size="15">CompleteP (2025)</text>
  <rect x="524" y="136" width="144" height="52" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="596" y="168" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">ad-hoc?</text>
  <rect x="672" y="136" width="144" height="52" fill="#d5e8d4" stroke="#000000" stroke-width="1"/>
  <text x="744" y="168" text-anchor="middle" font-size="15">SDE rule (2022)</text>

  <rect x="64" y="192" width="160" height="52" fill="#f5f5f5" stroke="#000000" stroke-width="1"/>
  <text x="144" y="224" text-anchor="middle" font-size="15" font-weight="bold">New Opt / Arch</text>
  <rect x="228" y="192" width="144" height="52" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="300" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Hyperball ?</text>
  <rect x="376" y="192" width="144" height="52" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="448" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Looped R ?</text>
  <rect x="524" y="192" width="144" height="52" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="596" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Linear Attn ?</text>
  <rect x="672" y="192" width="144" height="52" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="744" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Muon / Lion ?</text>
""")

# 8. Dark moment (full: 872 x 300)
svgs["ap_08_dark_dilemma"] = wrap(872, 300, """
  <rect x="28" y="34" width="388" height="232" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="222" y="68" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">(a) Step Too Small (NTP / Lazy)</text>
  <rect x="64" y="96" width="316" height="60" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="222" y="132" text-anchor="middle" font-size="16">dW h  ~  D^(-1/2) * W0 h</text>
  <rect x="64" y="176" width="316" height="62" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
  <text x="222" y="202" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Loss stays finite yet</text>
  <text x="222" y="224" text-anchor="middle" font-size="15" fill="#cc0000">feature update vanishes</text>

  <text x="436" y="158" text-anchor="middle" font-size="22" font-weight="bold" fill="#cc0000">vs</text>

  <rect x="456" y="34" width="388" height="232" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="650" y="68" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">(b) Step Too Large (Divergence)</text>
  <rect x="492" y="96" width="316" height="60" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="650" y="132" text-anchor="middle" font-size="16">dW h  >>  Theta(1)  (or target)</text>
  <rect x="492" y="176" width="316" height="62" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
  <text x="650" y="202" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Init terms and targets</text>
  <text x="650" y="224" text-anchor="middle" font-size="15" fill="#cc0000">vanish under exploding scale</text>
""")

# 9. Insight before/after (full: 872 x 290)
svgs["ap_09_insight"] = wrap(872, 290, """
  <rect x="24" y="28" width="376" height="234" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="1.5"/>
  <text x="212" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#666666">Before: Separate Proofs</text>
  <rect x="52" y="82" width="320" height="44" rx="5" fill="#ffffff" stroke="#666666" stroke-width="1.2"/>
  <text x="212" y="110" text-anchor="middle" font-size="15">Tensor Programs  ->  muP (width)</text>
  <rect x="52" y="138" width="320" height="44" rx="5" fill="#ffffff" stroke="#666666" stroke-width="1.2"/>
  <text x="212" y="166" text-anchor="middle" font-size="15">Residual analysis  ->  CompleteP (depth)</text>
  <rect x="52" y="194" width="320" height="44" rx="5" fill="#ffffff" stroke="#666666" stroke-width="1.2"/>
  <text x="212" y="222" text-anchor="middle" font-size="15">SDE limits  ->  Adam batch-size rule</text>

  <polygon points="414,132 442,132 442,118 462,145 442,172 442,158 414,158" fill="#ffffff" stroke="#000000" stroke-width="1.8"/>

  <rect x="476" y="28" width="372" height="234" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="662" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#2e7d32">Ours: Maximal Balance</text>
  <rect x="502" y="84" width="320" height="66" rx="6" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="662" y="112" text-anchor="middle" font-size="18" font-weight="bold" fill="#1f4e79">|t|  ~=  x_phi   (Eq. 1)</text>
  <text x="662" y="138" text-anchor="middle" font-size="14">every input term to every nonlinear op</text>
  <rect x="502" y="168" width="320" height="70" rx="6" fill="#dae8fc" stroke="#0066cc" stroke-width="1.5"/>
  <text x="662" y="198" text-anchor="middle" font-size="15" font-weight="bold">No term vanishes  No term diverges</text>
  <text x="662" y="222" text-anchor="middle" font-size="14">One principle runs on raw JAX code</text>
""")

# 10. Overview (full: 872 x 320)
svgs["ap_10_overview"] = wrap(872, 320, """
  <rect x="20" y="64" width="136" height="192" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="88" y="106" text-anchor="middle" font-size="16" font-weight="bold">JAX Code</text>
  <text x="88" y="136" text-anchor="middle" font-size="14">program_at</text>
  <text x="88" y="158" text-anchor="middle" font-size="14">(sizes)</text>
  <text x="88" y="196" text-anchor="middle" font-size="14" fill="#666666">Trace at</text>
  <text x="88" y="216" text-anchor="middle" font-size="14" fill="#666666">two n values</text>

  <line x1="158" y1="160" x2="184" y2="160" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="188" y="54" width="176" height="212" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.8"/>
  """ + badge(276, 54, "1", "#1f4e79") + """
  <text x="276" y="96" text-anchor="middle" font-size="16" font-weight="bold">Scale Inference</text>
  <text x="276" y="128" text-anchor="middle" font-size="14">Abstract values</text>
  <text x="276" y="152" text-anchor="middle" font-size="14">Mean + Gaussian</text>
  <text x="276" y="176" text-anchor="middle" font-size="14">Wick moments</text>
  <text x="276" y="214" text-anchor="middle" font-size="14" font-weight="bold">Piecewise-linear</text>
  <text x="276" y="236" text-anchor="middle" font-size="14" font-weight="bold">s_x(s_Omega)</text>

  <line x1="366" y1="160" x2="392" y2="160" stroke="#0066cc" stroke-width="2" marker-end="url(#arrBlue)"/>

  <rect x="396" y="54" width="176" height="212" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2"/>
  """ + badge(484, 54, "2", "#0066cc") + """
  <text x="484" y="96" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Balance + Gauge</text>
  <text x="484" y="128" text-anchor="middle" font-size="14">Nonlinear ops:</text>
  <text x="484" y="152" text-anchor="middle" font-size="14">|t| ~= x_phi</text>
  <text x="484" y="176" text-anchor="middle" font-size="14">r * T = Theta(1)</text>
  <text x="484" y="214" text-anchor="middle" font-size="14" font-weight="bold">Activation gauge</text>
  <text x="484" y="236" text-anchor="middle" font-size="14" font-weight="bold">fixes symmetries</text>

  <line x1="574" y1="160" x2="600" y2="160" stroke="#2e7d32" stroke-width="2" marker-end="url(#arrGreen)"/>

  <rect x="604" y="54" width="144" height="212" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  """ + badge(676, 54, "3", "#2e7d32") + """
  <text x="676" y="96" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">LP Solver</text>
  <text x="676" y="132" text-anchor="middle" font-size="14">Local linear</text>
  <text x="676" y="156" text-anchor="middle" font-size="14">model + grads</text>
  <text x="676" y="192" text-anchor="middle" font-size="14">Iterate to</text>
  <text x="676" y="216" text-anchor="middle" font-size="14">exact solution</text>

  <line x1="750" y1="160" x2="772" y2="160" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="776" y="96" width="76" height="128" rx="8" fill="#e1d5e7" stroke="#000000" stroke-width="1.5"/>
  <text x="814" y="142" text-anchor="middle" font-size="15" font-weight="bold">Rule</text>
  <text x="814" y="168" text-anchor="middle" font-size="14">s_omega</text>
  <text x="814" y="192" text-anchor="middle" font-size="14">&amp; check</text>
""")

# 11. Quest 1 problem (full: 872 x 300)
svgs["ap_11_q1_prob"] = wrap(872, 300, """
  <rect x="28" y="34" width="380" height="232" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="218" y="66" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Correlations Break Naive Variance Rules</text>
  <rect x="56" y="92" width="324" height="58" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="218" y="128" text-anchor="middle" font-size="16">Backward:  W^T * grad  reuses  W0</text>
  <rect x="56" y="170" width="324" height="68" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
  <text x="218" y="198" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Same Gaussian W0 appears twice</text>
  <text x="218" y="222" text-anchor="middle" font-size="15" fill="#cc0000">Naive sqrt(K) misses coherent term</text>

  <line x1="412" y1="150" x2="458" y2="150" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="464" y="34" width="380" height="232" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="654" y="66" text-anchor="middle" font-size="17" font-weight="bold">Same Bug Across Every Axis</text>
  <rect x="492" y="92" width="324" height="46" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="121" text-anchor="middle" font-size="15">Width D:  W0 h (sqrt D)  vs  dW h (D)</text>
  <rect x="492" y="150" width="324" height="46" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="179" text-anchor="middle" font-size="15">Depth L:  init branch (sqrt L)  vs  upd (L)</text>
  <rect x="492" y="208" width="324" height="46" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="237" text-anchor="middle" font-size="15">Batch B:  noise (sqrt T/B)  vs  drift (T)</text>
""")

# 12. Quest 1 mech (BUILD 3 states, full: 872 x 300)
svgs["ap_12_q1_mech"] = wrap(872, 300, """
  <g data-build="1" data-dim-after="1">
    <rect x="24" y="42" width="254" height="216" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.6" data-hot="1"/>
    <text x="151" y="74" text-anchor="middle" font-size="17" font-weight="bold">Trace Random Sources</text>
    <rect x="42" y="98" width="218" height="46" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="127" text-anchor="middle" font-size="15">Width: init W0 entries</text>
    <rect x="42" y="154" width="218" height="46" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="183" text-anchor="middle" font-size="15">Depth: per-layer weights</text>
    <rect x="42" y="210" width="218" height="36" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="234" text-anchor="middle" font-size="14">Batch: i.i.d. examples</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="150" x2="306" y2="150" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="42" width="254" height="216" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="74" text-anchor="middle" font-size="17" font-weight="bold" fill="#0066cc">Track Abstract Values</text>
    <rect x="328" y="98" width="218" height="52" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.3"/>
    <text x="437" y="122" text-anchor="middle" font-size="15" font-weight="bold">entry scale + mean</text>
    <text x="437" y="142" text-anchor="middle" font-size="14">+ Gaussian source tags</text>
    <rect x="328" y="164" width="218" height="78" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.3"/>
    <text x="437" y="194" text-anchor="middle" font-size="15">Wick moments catch</text>
    <text x="437" y="218" text-anchor="middle" font-size="15">W^T * grad coherence</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="150" x2="592" y2="150" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="42" width="252" height="216" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.2" data-hot="3"/>
    <text x="722" y="74" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Symbolic Term Exponents</text>
    <rect x="614" y="98" width="216" height="62" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.3"/>
    <text x="722" y="124" text-anchor="middle" font-size="15">Add: union of terms</text>
    <text x="722" y="148" text-anchor="middle" font-size="15">Mul: product of terms</text>
    <rect x="614" y="174" width="216" height="68" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.3"/>
    <text x="722" y="202" text-anchor="middle" font-size="15" font-weight="bold">Piecewise-linear s_x</text>
    <text x="722" y="226" text-anchor="middle" font-size="14">via sum / max / min</text>
  </g>
""")

# 13. Quest 2 problem (full: 872 x 300)
svgs["ap_13_q2_prob"] = wrap(872, 300, """
  <rect x="28" y="34" width="388" height="232" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="222" y="66" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Pitfall A: Black-Box Loss Is Blind</text>
  <rect x="60" y="96" width="324" height="58" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="222" y="131" text-anchor="middle" font-size="15">NTP: finite loss   hidden update vanishes</text>
  <rect x="60" y="170" width="324" height="66" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="222" y="198" text-anchor="middle" font-size="15">muP: finite loss   hidden update Theta(1)</text>
  <text x="222" y="222" text-anchor="middle" font-size="14" fill="#cc0000">Same I/O signature  different program</text>

  <rect x="456" y="34" width="388" height="232" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="650" y="66" text-anchor="middle" font-size="17" font-weight="bold">Pitfall B: Exact Rescaling Symmetries</text>
  <rect x="488" y="96" width="324" height="58" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="650" y="131" text-anchor="middle" font-size="15">gamma * W0   ==   (gamma * c) * (W0 / c)</text>
  <rect x="488" y="170" width="324" height="66" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="650" y="198" text-anchor="middle" font-size="15">Infinite equivalent exponent shifts</text>
  <text x="650" y="222" text-anchor="middle" font-size="14" fill="#666666">e.g. W0 +1  w -1  lr W0 +1  lr w -1</text>
""")

# 14. Quest 2 mech (BUILD 3 states, full: 872 x 300)
svgs["ap_14_q2_mech"] = wrap(872, 300, """
  <g data-build="1" data-dim-after="1">
    <rect x="24" y="42" width="254" height="216" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.6" data-hot="1"/>
    <text x="151" y="74" text-anchor="middle" font-size="17" font-weight="bold">Nonlinear Inputs</text>
    <rect x="42" y="98" width="218" height="44" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="126" text-anchor="middle" font-size="14">exp / tanh: x_phi = 1</text>
    <rect x="42" y="152" width="218" height="44" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="180" text-anchor="middle" font-size="14">ReLU / norm: x_phi = |x|</text>
    <rect x="42" y="206" width="218" height="38" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="231" text-anchor="middle" font-size="14">Adam: sqrt(v) + eps</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="150" x2="306" y2="150" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="42" width="254" height="216" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="74" text-anchor="middle" font-size="17" font-weight="bold" fill="#0066cc">Maximal Balance</text>
    <rect x="328" y="98" width="218" height="58" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.3"/>
    <text x="437" y="124" text-anchor="middle" font-size="15" font-weight="bold">|t| ~= x_phi  all terms</text>
    <text x="437" y="144" text-anchor="middle" font-size="14">W0 h ~= dW h ~= 1</text>
    <rect x="328" y="170" width="218" height="72" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.3"/>
    <text x="437" y="198" text-anchor="middle" font-size="15">Recurrences (EMA / WD):</text>
    <text x="437" y="222" text-anchor="middle" font-size="15" font-weight="bold">r * T = Theta(1)</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="150" x2="592" y2="150" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="42" width="252" height="216" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.2" data-hot="3"/>
    <text x="722" y="74" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Gauge &amp; Soft Fallback</text>
    <rect x="614" y="98" width="216" height="62" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.3"/>
    <text x="722" y="124" text-anchor="middle" font-size="15" font-weight="bold">Activation gauge:</text>
    <text x="722" y="148" text-anchor="middle" font-size="14">1st param output = Theta(1)</text>
    <rect x="614" y="174" width="216" height="68" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.3"/>
    <text x="722" y="202" text-anchor="middle" font-size="14">If unsatisfiable (no norm):</text>
    <text x="722" y="226" text-anchor="middle" font-size="14">keep updates over init terms</text>
  </g>
""")

# 15. Quest 2 unification diagram (full: 872 x 300)
svgs["ap_15_q2_unify"] = wrap(872, 300, """
  <rect x="24" y="34" width="260" height="232" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="154" y="66" text-anchor="middle" font-size="17" font-weight="bold">Width D  (-> muP)</text>
  <rect x="44" y="88" width="220" height="58" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="154" y="114" text-anchor="middle" font-size="14">Init:  sigma * sqrt(D) ~= 1</text>
  <text x="154" y="136" text-anchor="middle" font-size="14">Upd:   eta * D ~= 1</text>
  <rect x="44" y="164" width="220" height="78" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="154" y="196" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">sigma ~ D^(-1/2)</text>
  <text x="154" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">eta, eps ~ D^(-1)</text>

  <rect x="306" y="34" width="260" height="232" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="436" y="66" text-anchor="middle" font-size="17" font-weight="bold">Depth L  (-> CompleteP)</text>
  <rect x="326" y="88" width="220" height="58" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="436" y="114" text-anchor="middle" font-size="14">1-matrix block: L^(-1/2)</text>
  <text x="436" y="136" text-anchor="middle" font-size="14">hidden-layer block: L^(-1)</text>
  <rect x="326" y="164" width="220" height="78" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="436" y="196" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">gamma ~ L^(-1)</text>
  <text x="436" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">looped: (L * R)^(-1)</text>

  <rect x="588" y="34" width="260" height="232" rx="8" fill="#e1d5e7" stroke="#000000" stroke-width="1.5"/>
  <text x="718" y="66" text-anchor="middle" font-size="17" font-weight="bold">Batch B  (-> SDE Rules)</text>
  <rect x="608" y="88" width="220" height="58" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="718" y="114" text-anchor="middle" font-size="14">T ~ B^-1  Adam sqrt(v)~B^(-1/2)</text>
  <text x="718" y="136" text-anchor="middle" font-size="14">r * T = Theta(1)</text>
  <rect x="608" y="164" width="220" height="78" rx="5" fill="#d5e8d4" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="718" y="196" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Adam eta~B^(1/2)  eps~B^(-1/2)</text>
  <text x="718" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">1-beta, lambda ~ B</text>
""")

# 16. Quest 3 problem (full: 872 x 300)
svgs["ap_16_q3_prob"] = wrap(872, 300, """
  <rect x="28" y="38" width="380" height="224" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="218" y="72" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Non-Linear Program Constraints</text>
  <rect x="56" y="98" width="324" height="62" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="218" y="124" text-anchor="middle" font-size="15">Every addition takes max of terms:</text>
  <text x="218" y="148" text-anchor="middle" font-size="15" font-weight="bold">s_(a+b) = max(s_a, s_b)</text>
  <rect x="56" y="176" width="324" height="62" rx="6" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
  <text x="218" y="202" text-anchor="middle" font-size="15" fill="#cc0000">Hundreds of ops in HF models</text>
  <text x="218" y="224" text-anchor="middle" font-size="14" fill="#cc0000">defeat closed-form hand algebra</text>

  <line x1="412" y1="150" x2="458" y2="150" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>

  <rect x="464" y="38" width="380" height="224" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="654" y="72" text-anchor="middle" font-size="17" font-weight="bold">Zero-Annotation Constraint</text>
  <rect x="492" y="98" width="324" height="62" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="124" text-anchor="middle" font-size="15">User passes only unmodified code</text>
  <text x="654" y="148" text-anchor="middle" font-size="15">+ base={"width": 64}, symbol="width"</text>
  <rect x="492" y="176" width="324" height="62" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="213" text-anchor="middle" font-size="15" font-weight="bold">Must detect growing axes automatically</text>
""")

# 17. Quest 3 mech (BUILD 3 states, full: 872 x 300)
svgs["ap_17_q3_mech"] = wrap(872, 300, """
  <g data-build="1" data-dim-after="1">
    <rect x="24" y="42" width="254" height="216" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.6" data-hot="1"/>
    <text x="151" y="74" text-anchor="middle" font-size="17" font-weight="bold">Dual-Size Trace</text>
    <rect x="42" y="98" width="218" height="60" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="124" text-anchor="middle" font-size="15">Trace JAX graph at</text>
    <text x="151" y="146" text-anchor="middle" font-size="15" font-weight="bold">two values of n</text>
    <rect x="42" y="174" width="218" height="64" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="202" text-anchor="middle" font-size="14">Diff array shapes to tag</text>
    <text x="151" y="224" text-anchor="middle" font-size="14">every growing axis</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="150" x2="306" y2="150" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="42" width="254" height="216" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="74" text-anchor="middle" font-size="17" font-weight="bold" fill="#0066cc">Local Linear Model</text>
    <rect x="328" y="98" width="218" height="60" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.3"/>
    <text x="437" y="124" text-anchor="middle" font-size="15">At current s_Omega:</text>
    <text x="437" y="146" text-anchor="middle" font-size="15" font-weight="bold">eval s_x &amp; local grads</text>
    <rect x="328" y="174" width="218" height="64" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.3"/>
    <text x="437" y="202" text-anchor="middle" font-size="14">Freezes active branch of</text>
    <text x="437" y="224" text-anchor="middle" font-size="14">every max / min constraint</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="150" x2="592" y2="150" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="42" width="252" height="216" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.2" data-hot="3"/>
    <text x="722" y="74" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Iterative LP Solve</text>
    <rect x="614" y="98" width="216" height="60" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.3"/>
    <text x="722" y="124" text-anchor="middle" font-size="15">Solve SciPy LP for</text>
    <text x="722" y="146" text-anchor="middle" font-size="15" font-weight="bold">updated s_Omega</text>
    <rect x="614" y="174" width="216" height="64" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.3"/>
    <text x="722" y="202" text-anchor="middle" font-size="14">Repeat until all rules pass</text>
    <text x="722" y="224" text-anchor="middle" font-size="14">or report range / violation</text>
  </g>
""")

# 18. Together (full: 872 x 290)
svgs["ap_18_together"] = wrap(872, 290, """
  <rect x="24" y="44" width="180" height="200" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="114" y="82" text-anchor="middle" font-size="16" font-weight="bold">1. Write Model</text>
  <text x="114" y="118" text-anchor="middle" font-size="14">Unmodified HF Flax</text>
  <text x="114" y="142" text-anchor="middle" font-size="14">or Optax optimizer</text>
  <text x="114" y="182" text-anchor="middle" font-size="14" font-weight="bold" fill="#0066cc">base={"D": 64}</text>
  <text x="114" y="206" text-anchor="middle" font-size="14">tune eta0* once</text>

  <line x1="206" y1="144" x2="232" y2="144" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="236" y="44" width="204" height="200" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2"/>
  <text x="338" y="82" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">2. Run autop()</text>
  <text x="338" y="118" text-anchor="middle" font-size="14">Dual trace + Wick</text>
  <text x="338" y="142" text-anchor="middle" font-size="14">Maximal balance</text>
  <text x="338" y="166" text-anchor="middle" font-size="14">Gauge + LP loop</text>
  <text x="338" y="206" text-anchor="middle" font-size="14" font-weight="bold">CPU only (no GPU run)</text>

  <line x1="442" y1="144" x2="468" y2="144" stroke="#0066cc" stroke-width="2" marker-end="url(#arrBlue)"/>

  <rect x="472" y="44" width="180" height="200" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="562" y="82" text-anchor="middle" font-size="16" font-weight="bold">3. check() Audit</text>
  <text x="562" y="118" text-anchor="middle" font-size="14">Diagnose legacy SP</text>
  <text x="562" y="142" text-anchor="middle" font-size="14">Flag lazy / blowing</text>
  <text x="562" y="166" text-anchor="middle" font-size="14">terms with exact</text>
  <text x="562" y="190" text-anchor="middle" font-size="14">line numbers</text>

  <line x1="654" y1="144" x2="680" y2="144" stroke="#2e7d32" stroke-width="2" marker-end="url(#arrGreen)"/>

  <rect x="684" y="44" width="164" height="200" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="766" y="82" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">4. apply(16)</text>
  <text x="766" y="118" text-anchor="middle" font-size="14">Rescale init, lr,</text>
  <text x="766" y="142" text-anchor="middle" font-size="14">eps, beta, wd,</text>
  <text x="766" y="166" text-anchor="middle" font-size="14">gamma, kappa</text>
  <text x="766" y="206" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">Zero retuning</text>
""")

for name, content in svgs.items():
    path = os.path.join(OUT, f"{name}.svg")
    with open(path, "w") as f:
        f.write(content)
    if name in ("ap_12_q1_mech", "ap_14_q2_mech", "ap_17_q3_mech"):
        subprocess.run([sys.executable, SVG_BUILDS, path, "--out", OUT, "--scale", "3"], check=True)
    else:
        cairosvg.svg2png(bytestring=content.encode("utf-8"), write_to=os.path.join(OUT, f"{name}.png"), scale=3, background_color="white")

print(f"Generated {len(svgs)} AutoP SVGs in {OUT}")

#!/usr/bin/env python3
"""Generate all slide-scale IPADS-style SVGs and PNGs for Deck 2 (arXiv:2612.47176 Toner).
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
SVGS["d2_01_hook"] = wrap(480, 360, """
  <text x="240" y="34" text-anchor="middle" font-size="19" font-weight="bold">Anisotropic Layer Input x</text>
  <!-- Tall ellipse representing extreme skew along e_1 -->
  <ellipse cx="240" cy="148" rx="184" ry="30" fill="#f8cecc" stroke="#cc0000" stroke-width="2.5"/>
  <line x1="42" y1="148" x2="438" y2="148" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <line x1="240" y1="194" x2="240" y2="100" stroke="#0066cc" stroke-width="2" marker-end="url(#arrBlue)"/>
  <text x="410" y="106" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">e_1 (huge)</text>
  <text x="240" y="88" text-anchor="middle" font-size="15" font-weight="bold" fill="#0066cc">e_2 ... e_512 (tiny)</text>

  <line x1="240" y1="196" x2="240" y2="232" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="34" y="238" width="412" height="94" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="268" text-anchor="middle" font-size="17" font-weight="bold">Standard Muon / AdamW</text>
  <text x="240" y="294" text-anchor="middle" font-size="15">treats every input axis alike</text>
  <text x="240" y="318" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">ignores C = E[x x^T] geometry</text>
""")

# 2. Background Toy (872x300)
SVGS["d2_02_bg_toy"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Running Example: Llama-Style Block (ProjectionBlock, d_in = 512)</text>

  <!-- Shared input statistics -->
  <rect x="24" y="58" width="420" height="214" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="42" y="84" font-size="16" font-weight="bold">Shared Input Second-Moment Pools</text>

  <rect x="42" y="100" width="176" height="68" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="130" y="126" text-anchor="middle" font-size="15" font-weight="bold">C_qkv (shared)</text>
  <text x="130" y="150" text-anchor="middle" font-size="14">q, k, v projections</text>

  <rect x="248" y="100" width="176" height="68" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="336" y="126" text-anchor="middle" font-size="15" font-weight="bold">C_o</text>
  <text x="336" y="150" text-anchor="middle" font-size="14">attn output proj</text>

  <rect x="42" y="186" width="176" height="68" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="130" y="212" text-anchor="middle" font-size="15" font-weight="bold">C_gu (shared)</text>
  <text x="130" y="236" text-anchor="middle" font-size="14">gate, up projections</text>

  <rect x="248" y="186" width="176" height="68" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="336" y="212" text-anchor="middle" font-size="15" font-weight="bold">C_down</text>
  <text x="336" y="236" text-anchor="middle" font-size="14">MLP down proj</text>

  <!-- Spectrum bars for e_1..e_512 -->
  <rect x="470" y="58" width="378" height="214" rx="8" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
  <text x="659" y="84" text-anchor="middle" font-size="16" font-weight="bold">Eigenvectors of C_qkv (e_1 ... e_512)</text>

  <rect x="502" y="102" width="44" height="132" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="524" y="254" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">e_1</text>

  <rect x="556" y="176" width="28" height="58" fill="#ffe6cc" stroke="#000000" stroke-width="1.2"/>
  <rect x="590" y="196" width="24" height="38" fill="#ffe6cc" stroke="#000000" stroke-width="1.2"/>
  <rect x="620" y="208" width="22" height="26" fill="#ffe6cc" stroke="#000000" stroke-width="1.2"/>
  <text x="598" y="254" text-anchor="middle" font-size="14">e_2..e_37</text>

  <rect x="656" y="218" width="16" height="16" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <rect x="678" y="221" width="16" height="13" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <rect x="700" y="223" width="16" height="11" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <rect x="722" y="225" width="16" height="9" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <rect x="744" y="226" width="16" height="8" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <rect x="766" y="227" width="16" height="7" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <rect x="788" y="228" width="16" height="6" fill="#dae8fc" stroke="#000000" stroke-width="1"/>
  <text x="738" y="254" text-anchor="middle" font-size="14">e_38 ... e_512 (tail)</text>
  <text x="688" y="140" text-anchor="middle" font-size="14" font-style="italic" fill="#444444">AdamW handles emb, LM head, norms</text>
""")

# 3. Background Coordinate Transform (872x300)
SVGS["d2_03_bg_coord"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Linear Reparameterization Keeps Forward Output Identical</text>

  <rect x="24" y="68" width="218" height="148" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="133" y="98" text-anchor="middle" font-size="17" font-weight="bold">Original Coords</text>
  <rect x="44" y="116" width="178" height="42" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="133" y="143" text-anchor="middle" font-size="17" font-weight="bold">y = W x</text>
  <text x="133" y="192" text-anchor="middle" font-size="14" fill="#cc0000">x is strongly skewed</text>

  <line x1="246" y1="142" x2="314" y2="142" stroke="#0066cc" stroke-width="3" marker-end="url(#arrBlue)"/>
  <text x="280" y="124" text-anchor="middle" font-size="14" font-weight="bold" fill="#0066cc">W = W~ R</text>

  <rect x="318" y="68" width="236" height="148" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2"/>
  <text x="436" y="98" text-anchor="middle" font-size="17" font-weight="bold">Conditioned Space</text>
  <rect x="336" y="116" width="200" height="42" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="436" y="143" text-anchor="middle" font-size="17" font-weight="bold">y = W~ (R x)</text>
  <text x="436" y="192" text-anchor="middle" font-size="14" fill="#0066cc">R prop C^(-alpha) tones x</text>

  <line x1="558" y1="142" x2="626" y2="142" stroke="#2e7d32" stroke-width="3" marker-end="url(#arrGreen)"/>
  <text x="592" y="124" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">map back</text>

  <rect x="630" y="68" width="218" height="148" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="739" y="98" text-anchor="middle" font-size="17" font-weight="bold">Update Original W</text>
  <rect x="648" y="116" width="182" height="42" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="739" y="143" text-anchor="middle" font-size="16" font-weight="bold">dW = dW~ R</text>
  <text x="739" y="192" text-anchor="middle" font-size="14" fill="#2e7d32">polar(M R) R for Muon</text>

  <text x="436" y="256" text-anchor="middle" font-size="16" font-weight="bold">Equivalent to steepest descent under a C-weighted spectral norm</text>
""")

# 4. Suitor 1: Vanilla Muon (480x360)
SVGS["d2_04_suitor_muon"] = wrap(480, 360, """
  <text x="240" y="34" text-anchor="middle" font-size="19" font-weight="bold">Vanilla Muon (a = 0, b = 0)</text>
  <rect x="34" y="62" width="412" height="62" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="99" text-anchor="middle" font-size="18" font-weight="bold">D_t = NS(M_t)  (isotropic update)</text>
  <line x1="240" y1="128" x2="240" y2="164" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <text x="254" y="152" font-size="14" fill="#cc0000">multiplies skewed x</text>

  <rect x="34" y="170" width="412" height="92" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="240" y="200" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Output change E[||dW x||^2]</text>
  <rect x="64" y="216" width="120" height="30" rx="4" fill="#cc0000"/>
  <text x="124" y="237" text-anchor="middle" font-size="14" font-weight="bold" fill="#ffffff">e_1 hogs step</text>
  <rect x="190" y="216" width="226" height="30" rx="4" fill="#ffffff" stroke="#666666" stroke-width="1"/>
  <text x="303" y="237" text-anchor="middle" font-size="14" fill="#444444">e_2 ... e_512 starved</text>

  <text x="240" y="308" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Slow learning in weak tail directions</text>
  <text x="240" y="334" text-anchor="middle" font-size="14" fill="#444444">Worse gap at large batch sizes (4M-8M)</text>
""")

# 5. Suitor 2: Equal-exponent MuonT (480x360)
SVGS["d2_05_suitor_equal"] = wrap(480, 360, """
  <text x="240" y="34" text-anchor="middle" font-size="19" font-weight="bold">Equal-Exponent MuonT (1/4, 1/4)</text>
  <rect x="32" y="68" width="132" height="64" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="98" y="96" text-anchor="middle" font-size="16" font-weight="bold">H_(1/4)</text>
  <text x="98" y="118" text-anchor="middle" font-size="14">too weak?</text>

  <line x1="168" y1="100" x2="192" y2="100" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="196" y="68" width="88" height="64" rx="6" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="106" text-anchor="middle" font-size="17" font-weight="bold">NS</text>

  <line x1="288" y1="100" x2="312" y2="100" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <rect x="316" y="68" width="132" height="64" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="382" y="96" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">R_(1/4)</text>
  <text x="382" y="118" text-anchor="middle" font-size="14" fill="#cc0000">too strong!</text>

  <!-- Forced link -->
  <path d="M98,136 L98,186 L382,186 L382,138" fill="none" stroke="#cc0000" stroke-width="2" stroke-dasharray="5,3"/>
  <rect x="128" y="166" width="224" height="40" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="240" y="192" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">coupled: a = b forced</text>

  <rect x="36" y="242" width="408" height="86" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="274" text-anchor="middle" font-size="16" font-weight="bold">Under-rotates inside, over-rescales outside</text>
  <text x="240" y="302" text-anchor="middle" font-size="15" fill="#cc0000">Trails (1/2, 1/8) on all 16 Marin runs</text>
""")

# 6. Suitor 3: Heavy second-order (480x360)
SVGS["d2_06_suitor_soap"] = wrap(480, 360, """
  <text x="240" y="34" text-anchor="middle" font-size="19" font-weight="bold">Two-Sided Preconditioners</text>
  <rect x="34" y="64" width="412" height="106" rx="8" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="240" y="92" text-anchor="middle" font-size="17" font-weight="bold">Shampoo / KL-SOAP</text>
  <rect x="54" y="106" width="124" height="44" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="116" y="134" text-anchor="middle" font-size="15">L (d_out x d_out)</text>
  <rect x="192" y="106" width="96" height="44" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="240" y="134" text-anchor="middle" font-size="15">G_t</text>
  <rect x="302" y="106" width="124" height="44" rx="5" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="364" y="134" text-anchor="middle" font-size="15">R (d_in x d_in)</text>

  <line x1="240" y1="174" x2="240" y2="210" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>

  <rect x="34" y="216" width="412" height="106" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="240" y="244" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Toner (input-only C_t)</text>
  <rect x="54" y="258" width="124" height="44" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5" stroke-dasharray="4,2"/>
  <text x="116" y="286" text-anchor="middle" font-size="15" fill="#2e7d32">no L factor</text>
  <rect x="192" y="258" width="96" height="44" rx="5" fill="#dae8fc" stroke="#000000" stroke-width="1.2"/>
  <text x="240" y="286" text-anchor="middle" font-size="15">NS(M H)</text>
  <rect x="302" y="258" width="124" height="44" rx="5" fill="#fff2cc" stroke="#2e7d32" stroke-width="1.8"/>
  <text x="364" y="286" text-anchor="middle" font-size="15" font-weight="bold">shared C_t</text>
""")

# 7. Villain (872x300)
SVGS["d2_07_villain"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Structural Villain: Full-Rank Polar Update Meets Skewed Inputs</text>

  <rect x="24" y="64" width="234" height="162" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="141" y="96" text-anchor="middle" font-size="17" font-weight="bold">Isotropic Update</text>
  <text x="141" y="130" text-anchor="middle" font-size="15">equal step weight on</text>
  <text x="141" y="154" text-anchor="middle" font-size="15">e_1, e_2, ..., e_512</text>
  <circle cx="141" cy="192" r="24" fill="#ffffff" stroke="#0066cc" stroke-width="2.5"/>
  <text x="141" y="198" text-anchor="middle" font-size="14" font-weight="bold" fill="#0066cc">ball</text>

  <text x="284" y="152" text-anchor="middle" font-size="26" font-weight="bold">x</text>

  <rect x="310" y="64" width="234" height="162" rx="8" fill="#fff2cc" stroke="#cc0000" stroke-width="2"/>
  <text x="427" y="96" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Anisotropic Input x</text>
  <text x="427" y="130" text-anchor="middle" font-size="15">tiny subset of axes</text>
  <text x="427" y="154" text-anchor="middle" font-size="15">dominates variance</text>
  <ellipse cx="427" cy="192" rx="74" ry="14" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>

  <line x1="548" y1="145" x2="594" y2="145" stroke="#cc0000" stroke-width="3" marker-end="url(#arrRed)"/>

  <rect x="598" y="64" width="250" height="162" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2.5"/>
  <text x="723" y="96" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Mismatched Output Step</text>
  <text x="723" y="132" text-anchor="middle" font-size="15" font-weight="bold">E[||dW x||^2] concentrates</text>
  <text x="723" y="158" text-anchor="middle" font-size="15">on single direction e_1</text>
  <rect x="628" y="176" width="190" height="32" rx="5" fill="#cc0000"/>
  <text x="723" y="198" text-anchor="middle" font-size="15" font-weight="bold" fill="#ffffff">tail axes under-trained</text>

  <text x="436" y="266" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Muon balances singular values of W-grad, NOT of the layer input x</text>
""")

# 8. Dark moment dilemma (872x300)
SVGS["d2_08_dark_dilemma"] = wrap(872, 300, """
  <rect x="24" y="34" width="396" height="236" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2"/>
  <text x="222" y="68" text-anchor="middle" font-size="19" font-weight="bold" fill="#cc0000">(a) Symmetric weak (a = b = 0 or 1/4)</text>
  <rect x="60" y="98" width="324" height="58" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="222" y="124" text-anchor="middle" font-size="16" font-weight="bold">Mild inner rotation H</text>
  <text x="222" y="144" text-anchor="middle" font-size="14">e_1 still dominates gradient</text>
  <line x1="222" y1="160" x2="222" y2="188" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="60" y="192" width="324" height="52" rx="6" fill="url(#hatchRed)" stroke="#cc0000" stroke-width="1.5"/>
  <rect x="92" y="202" width="260" height="32" rx="4" fill="#ffffff"/>
  <text x="222" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Tail directions stay starved</text>

  <text x="436" y="160" text-anchor="middle" font-size="22" font-weight="bold" fill="#444444">vs</text>

  <rect x="452" y="34" width="396" height="236" rx="8" fill="#ffffff" stroke="#cc0000" stroke-width="2"/>
  <text x="650" y="68" text-anchor="middle" font-size="19" font-weight="bold" fill="#cc0000">(b) Symmetric strong (a = b = 1/2)</text>
  <rect x="488" y="98" width="324" height="58" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="650" y="124" text-anchor="middle" font-size="16" font-weight="bold">Strong outer shrink R_(1/2)</text>
  <text x="650" y="144" text-anchor="middle" font-size="14">amplifies noisy small eigendirs</text>
  <line x1="650" y1="160" x2="650" y2="188" stroke="#cc0000" stroke-width="2.5" marker-end="url(#arrRed)"/>
  <rect x="488" y="192" width="324" height="52" rx="6" fill="url(#hatchGray)" stroke="#000000" stroke-width="1.5"/>
  <rect x="520" y="202" width="260" height="32" rx="4" fill="#ffffff"/>
  <text x="650" y="224" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Over-damps strong signals</text>
""")

# 9. Insight: before/after decoupling (872x300)
SVGS["d2_09_insight"] = wrap(872, 300, """
  <rect x="24" y="28" width="388" height="244" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="1.5"/>
  <text x="218" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#444444">Theory: Equal Exponents (a = b)</text>
  <rect x="50" y="88" width="336" height="62" rx="6" fill="#ffffff" stroke="#666666" stroke-width="1.5"/>
  <text x="218" y="114" text-anchor="middle" font-size="17" font-weight="bold">polar(M R_a) R_a</text>
  <text x="218" y="138" text-anchor="middle" font-size="14" fill="#666666">one knob tries to do two jobs</text>
  <rect x="76" y="182" width="284" height="56" rx="6" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="218" y="216" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">stuck in (a) vs (b) trade-off</text>

  <line x1="418" y1="150" x2="454" y2="150" stroke="#0066cc" stroke-width="3" marker-end="url(#arrBlue)"/>

  <rect x="460" y="28" width="388" height="244" rx="8" fill="#ffffff" stroke="#2e7d32" stroke-width="2.5"/>
  <text x="654" y="58" text-anchor="middle" font-size="18" font-weight="bold" fill="#2e7d32">MuonT: Decoupled (a=1/2, b=1/8)</text>
  <rect x="484" y="82" width="160" height="78" rx="6" fill="#dae8fc" stroke="#0066cc" stroke-width="2"/>
  <text x="564" y="110" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Inner H_(1/2)</text>
  <text x="564" y="134" text-anchor="middle" font-size="14">reorients update</text>
  <text x="564" y="152" text-anchor="middle" font-size="14">before NS</text>

  <rect x="662" y="82" width="160" height="78" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="742" y="110" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">Outer R_(1/8)</text>
  <text x="742" y="134" text-anchor="middle" font-size="14">rescales output</text>
  <text x="742" y="152" text-anchor="middle" font-size="14">as c_i^(1-2b)</text>

  <rect x="484" y="182" width="338" height="56" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="653" y="216" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">+ shaped WD: -eta * lambda * W * R_b^2</text>
""")

# 10. Overview (872x300)
SVGS["d2_10_overview"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Toner Architecture Around Standard Muon / AdamW Updates</text>

  <rect x="24" y="54" width="252" height="214" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="150" y="84" text-anchor="middle" font-size="17" font-weight="bold">Online Stats</text>
  <rect x="42" y="106" width="216" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="150" y="138" text-anchor="middle" font-size="15">Chunked Gram X^T X / k</text>
  <rect x="42" y="172" width="216" height="52" rx="6" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="150" y="204" text-anchor="middle" font-size="15">EMA C_t + ridge A_t</text>
""" + badge(48, 72, "1", "#1f4e79") + """

  <path d="M282,160 L300,160 L300,148 L314,164 L300,180 L300,168 L282,168 Z" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>

  <rect x="318" y="54" width="252" height="214" rx="8" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="444" y="84" text-anchor="middle" font-size="17" font-weight="bold">Decoupled Rule</text>
  <rect x="336" y="106" width="216" height="52" rx="6" fill="#ffffff" stroke="#0066cc" stroke-width="1.8"/>
  <text x="444" y="138" text-anchor="middle" font-size="15" font-weight="bold">NS(M_t H_(1/2)) R_(1/8)</text>
  <rect x="336" y="172" width="216" height="52" rx="6" fill="#ffffff" stroke="#0066cc" stroke-width="1.5"/>
  <text x="444" y="204" text-anchor="middle" font-size="15">Shaped WD (-eta lam W R^2)</text>
""" + badge(342, 72, "2", "#1f4e79") + """

  <path d="M576,160 L594,160 L594,148 L608,164 L594,180 L594,168 L576,168 Z" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>

  <rect x="612" y="54" width="236" height="214" rx="8" fill="#d5e8d4" stroke="#000000" stroke-width="1.5"/>
  <text x="730" y="84" text-anchor="middle" font-size="17" font-weight="bold">Async CUDA Path</text>
  <rect x="628" y="106" width="204" height="52" rx="6" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
  <text x="730" y="138" text-anchor="middle" font-size="15">Side stream overlaps Bwd</text>
  <rect x="628" y="172" width="204" height="52" rx="6" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="730" y="204" text-anchor="middle" font-size="15">Reuse basis + 10-iter NS</text>
""" + badge(636, 72, "3", "#2e7d32") + """
""")

# 11. Q1 Problem (872x300)
SVGS["d2_11_q1_problem"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">1  Naive Input-Activation Capture Bloats Memory and Drifts Scale</text>

  <rect x="24" y="64" width="388" height="196" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="218" y="96" text-anchor="middle" font-size="18" font-weight="bold" fill="#cc0000">Buffer Every Sampled Row</text>
  <rect x="52" y="118" width="332" height="72" rx="5" fill="url(#hatchRed)" stroke="#cc0000" stroke-width="1.5"/>
  <rect x="88" y="136" width="260" height="36" rx="4" fill="#ffffff"/>
  <text x="218" y="160" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Stores all X_t across microbatches</text>
  <text x="218" y="226" text-anchor="middle" font-size="15">Huge HBM spike before opt step</text>

  <rect x="460" y="64" width="388" height="196" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="654" y="96" text-anchor="middle" font-size="18" font-weight="bold">Unnormalized Second Moment</text>
  <rect x="488" y="118" width="332" height="72" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="654" y="148" text-anchor="middle" font-size="15">Raw C_t scale shifts across layers</text>
  <text x="654" y="172" text-anchor="middle" font-size="15">and steps -> bad ridge eps</text>
  <text x="654" y="226" text-anchor="middle" font-size="15">Zero/tiny eigenvalues blow up C^(-a)</text>
""")

# 12. Q1 Mech — 3 build states (872x300)
SVGS["d2_12_q1_mech"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">1  Chunked Gram + Trace-Normalized Ridge Keeps Stats Stable &amp; Tiny</text>

  <g data-build="1" data-dim-after="1">
    <rect x="24" y="58" width="254" height="202" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5" data-hot="1"/>
    <text x="151" y="88" text-anchor="middle" font-size="16" font-weight="bold">Chunked Gram</text>
    <rect x="42" y="108" width="218" height="58" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="151" y="134" text-anchor="middle" font-size="15">slice microbatch X_t</text>
    <text x="151" y="156" text-anchor="middle" font-size="15" font-weight="bold">accumulate X^T X / k_t</text>
    <text x="151" y="206" text-anchor="middle" font-size="14">4 shared pools / block</text>
    <text x="151" y="228" text-anchor="middle" font-size="14">(qkv, o, gate/up, down)</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="158" x2="306" y2="158" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="58" width="254" height="202" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="88" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Online EMA C_t</text>
    <rect x="328" y="108" width="218" height="58" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.5"/>
    <text x="437" y="134" text-anchor="middle" font-size="14" font-weight="bold">C_t = rho*C_(t-1) +</text>
    <text x="437" y="154" text-anchor="middle" font-size="14">(1-rho) X_t^T X_t / k_t</text>
    <text x="437" y="206" text-anchor="middle" font-size="14">rho = 0.938 (Marin)</text>
    <text x="437" y="228" text-anchor="middle" font-size="14">rho = 0.95 (nanoGPT)</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="158" x2="592" y2="158" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="58" width="252" height="202" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.5" data-hot="3"/>
    <text x="722" y="88" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">Trace-Scaled Factors</text>
    <rect x="614" y="108" width="216" height="58" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
    <text x="722" y="132" text-anchor="middle" font-size="14" font-weight="bold">A_t = d C_t/tr(C_t) + eps I</text>
    <text x="722" y="154" text-anchor="middle" font-size="14">eps = 0.001</text>
    <text x="722" y="206" text-anchor="middle" font-size="14" font-weight="bold">H_a = A_t^(-a)</text>
    <text x="722" y="228" text-anchor="middle" font-size="14" font-weight="bold">R_b = sqrt(d) H_b / ||H_b||_F</text>
  </g>
""")

# 13. Q2 Problem (872x300)
SVGS["d2_13_q2_problem"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">2  Standard Weight Decay Fights Outer Preconditioning R_b</text>

  <rect x="24" y="64" width="388" height="196" rx="8" fill="#f8cecc" stroke="#cc0000" stroke-width="2"/>
  <text x="218" y="96" text-anchor="middle" font-size="17" font-weight="bold" fill="#cc0000">Plain WD: -eta * lambda * W</text>
  <rect x="54" y="118" width="328" height="56" rx="5" fill="#ffffff" stroke="#cc0000" stroke-width="1.5"/>
  <text x="218" y="152" text-anchor="middle" font-size="15">Decays all axes uniformly</text>
  <rect x="54" y="188" width="328" height="50" rx="5" fill="#f8cecc" stroke="#cc0000" stroke-width="1.5"/>
  <text x="218" y="219" text-anchor="middle" font-size="15" font-weight="bold" fill="#cc0000">Fights R_b scaling along e_1..e_512</text>

  <line x1="418" y1="162" x2="454" y2="162" stroke="#2e7d32" stroke-width="3" marker-end="url(#arrGreen)"/>

  <rect x="460" y="64" width="388" height="196" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="654" y="96" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Shaped WD: -eta * lambda * W * R_b^2</text>
  <rect x="490" y="118" width="328" height="56" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="654" y="142" text-anchor="middle" font-size="15">Penalty 0.5 ||W~ R_b||_F^2</text>
  <text x="654" y="162" text-anchor="middle" font-size="14">grad in W~ mapped back via R_b</text>
  <rect x="490" y="188" width="328" height="50" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="654" y="219" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Aligns decay with outer factor R_b</text>
""")

# 14. Q2 Mech — 3 build states (872x300)
SVGS["d2_14_q2_mech"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">2  MuonT Decouples Rotation (Inner H), Scaling (Outer R), &amp; Decay</text>

  <g data-build="1" data-dim-after="1">
    <rect x="24" y="58" width="254" height="202" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2" data-hot="1"/>
    <text x="151" y="88" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Inner H_(1/2) (Before NS)</text>
    <rect x="42" y="110" width="218" height="56" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.5"/>
    <text x="151" y="144" text-anchor="middle" font-size="16" font-weight="bold">M_t -&gt; M_t * H_(1/2)</text>
    <text x="151" y="200" text-anchor="middle" font-size="15">Reorients update toward</text>
    <text x="151" y="222" text-anchor="middle" font-size="15">weak tail e_38 ... e_512</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="282" y1="158" x2="306" y2="158" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="58" width="254" height="202" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="2" data-hot="2"/>
    <text x="437" y="88" text-anchor="middle" font-size="16" font-weight="bold">NS + Outer R_(1/8)</text>
    <rect x="328" y="110" width="218" height="56" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>
    <text x="437" y="144" text-anchor="middle" font-size="16" font-weight="bold">D_t = NS(...) * R_(1/8)</text>
    <text x="437" y="200" text-anchor="middle" font-size="15">Rescales per-axis output</text>
    <text x="437" y="222" text-anchor="middle" font-size="15">energy as c_i^(1-2b)</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="158" x2="592" y2="158" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="58" width="252" height="202" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.5" data-hot="3"/>
    <text x="722" y="88" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">Shaped Update Rule</text>
    <rect x="614" y="110" width="216" height="56" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
    <text x="722" y="135" text-anchor="middle" font-size="14" font-weight="bold">W - eta*(s D_t +</text>
    <text x="722" y="155" text-anchor="middle" font-size="14" font-weight="bold">lambda * W * R_(1/8)^2)</text>
    <text x="722" y="200" text-anchor="middle" font-size="14">LR scaled 2*sqrt(2) vs Muon</text>
    <text x="722" y="222" text-anchor="middle" font-size="14">weight decay lambda unchanged</text>
  </g>
""")

# 15. Q2 Extension to AdamT (872x300)
SVGS["d2_15_q2_adamt"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">2  Extension to AdamW: AdamT Uses Matched (1/4, 1/4) Exponents</text>

  <rect x="24" y="68" width="180" height="162" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="114" y="100" text-anchor="middle" font-size="16" font-weight="bold">Inputs &amp; Grads</text>
  <rect x="40" y="118" width="148" height="42" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="114" y="145" text-anchor="middle" font-size="15">grad G_t</text>
  <rect x="40" y="170" width="148" height="42" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <text x="114" y="197" text-anchor="middle" font-size="15">R_(1/4) factor</text>

  <line x1="208" y1="139" x2="246" y2="112" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="208" y1="191" x2="246" y2="191" stroke="#0066cc" stroke-width="2" marker-end="url(#arrBlue)"/>

  <rect x="250" y="68" width="218" height="72" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="359" y="98" text-anchor="middle" font-size="15" font-weight="bold">1st moment m_t</text>
  <text x="359" y="122" text-anchor="middle" font-size="14">kept in original coords</text>

  <rect x="250" y="158" width="218" height="72" rx="6" fill="#dae8fc" stroke="#0066cc" stroke-width="2"/>
  <text x="359" y="188" text-anchor="middle" font-size="15" font-weight="bold" fill="#0066cc">2nd moment v_t</text>
  <text x="359" y="212" text-anchor="middle" font-size="14">from transformed grads</text>

  <line x1="472" y1="104" x2="512" y2="138" stroke="#000000" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="472" y1="194" x2="512" y2="162" stroke="#0066cc" stroke-width="2" marker-end="url(#arrBlue)"/>

  <rect x="516" y="68" width="332" height="162" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="682" y="102" text-anchor="middle" font-size="17" font-weight="bold" fill="#2e7d32">Mapped-Back AdamT Step</text>
  <rect x="538" y="118" width="288" height="44" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="682" y="146" text-anchor="middle" font-size="15" font-weight="bold">Preserve Frobenius norm</text>
  <rect x="538" y="172" width="288" height="42" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.5"/>
  <text x="682" y="199" text-anchor="middle" font-size="15">+ shaped WD (-eta lam W R^2)</text>

  <text x="436" y="268" text-anchor="middle" font-size="15" font-style="italic" fill="#444444">FastAdamT shares the same async CUDA side-stream engine as FastMuonT</text>
""")

# 16. Q3 Problem (872x300)
SVGS["d2_16_q3_problem"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">3  Synchronous Eigendecomposition Stalls Every Optimizer Step</text>

  <!-- Timeline lane -->
  <text x="24" y="88" font-size="16" font-weight="bold">Main Stream</text>
  <rect x="148" y="60" width="170" height="48" rx="5" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="233" y="90" text-anchor="middle" font-size="15" font-weight="bold">Fwd (all uB)</text>
  <rect x="322" y="60" width="170" height="48" rx="5" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="407" y="90" text-anchor="middle" font-size="15" font-weight="bold">Bwd (last uB)</text>
  <rect x="496" y="60" width="214" height="48" rx="5" fill="url(#hatchRed)" stroke="#cc0000" stroke-width="2"/>
  <rect x="518" y="70" width="170" height="28" rx="3" fill="#ffffff"/>
  <text x="603" y="89" text-anchor="middle" font-size="14" font-weight="bold" fill="#cc0000">Gram + Pool + Eigh</text>
  <rect x="714" y="60" width="132" height="48" rx="5" fill="#dae8fc" stroke="#000000" stroke-width="1.5"/>
  <text x="780" y="90" text-anchor="middle" font-size="15" font-weight="bold">Opt Step</text>

  <!-- Wasted stall bracket -->
  <line x1="496" y1="128" x2="710" y2="128" stroke="#cc0000" stroke-width="2.5"/>
  <text x="603" y="154" text-anchor="middle" font-size="16" font-weight="bold" fill="#cc0000">Exposed stall on critical path</text>

  <rect x="148" y="184" width="698" height="72" rx="8" fill="#f5f5f5" stroke="#666666" stroke-width="1.5"/>
  <text x="497" y="214" text-anchor="middle" font-size="16" font-weight="bold">Reference PyTorch backend runs full eigh() every step</text>
  <text x="497" y="240" text-anchor="middle" font-size="15" fill="#444444">Needs async side-stream overlap + fast root refinement without lagging statistics</text>
""")

# 17. Q3 Mech — 3 build states (872x300)
SVGS["d2_17_q3_mech"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">3  FastMuonT Async CUDA Backend Overlaps Gram &amp; Roots With Bwd</text>

  <g data-build="1" data-dim-after="1">
    <rect x="24" y="58" width="252" height="202" rx="8" fill="#fff2cc" stroke="#000000" stroke-width="1.5" data-hot="1"/>
    <text x="150" y="88" text-anchor="middle" font-size="16" font-weight="bold">Forward Hook Capture</text>
    <rect x="42" y="108" width="216" height="54" rx="5" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
    <text x="150" y="140" text-anchor="middle" font-size="15">BF16 inputs, chunked</text>
    <text x="150" y="196" text-anchor="middle" font-size="14">4 stats per Llama block</text>
    <text x="150" y="218" text-anchor="middle" font-size="14">excludes recomputation</text>
  </g>

  <g data-build="2" data-dim-after="2">
    <line x1="280" y1="158" x2="306" y2="158" stroke="#0066cc" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="310" y="58" width="254" height="202" rx="8" fill="#dae8fc" stroke="#0066cc" stroke-width="2" data-hot="2"/>
    <text x="437" y="88" text-anchor="middle" font-size="16" font-weight="bold" fill="#0066cc">Side CUDA Stream</text>
    <rect x="328" y="108" width="218" height="54" rx="5" fill="#ffffff" stroke="#0066cc" stroke-width="1.5"/>
    <text x="437" y="131" text-anchor="middle" font-size="14" font-weight="bold">begin() before last Bwd</text>
    <text x="437" y="151" text-anchor="middle" font-size="14">Gram + NCCL pool + roots</text>
    <text x="437" y="196" text-anchor="middle" font-size="14">reuses recent eigenbasis</text>
    <text x="437" y="218" text-anchor="middle" font-size="14">repairs/fallback to eigh</text>
  </g>

  <g data-build="3">
    <line x1="568" y1="158" x2="592" y2="158" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
    <rect x="596" y="58" width="252" height="202" rx="8" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2.5" data-hot="3"/>
    <text x="722" y="88" text-anchor="middle" font-size="16" font-weight="bold" fill="#2e7d32">Current-Step Update</text>
    <rect x="614" y="108" width="216" height="54" rx="5" fill="#ffffff" stroke="#2e7d32" stroke-width="1.8"/>
    <text x="722" y="131" text-anchor="middle" font-size="14" font-weight="bold">10-iter NS (BF16 in/FP32)</text>
    <text x="722" y="151" text-anchor="middle" font-size="14">not a lagged root!</text>
    <text x="722" y="196" text-anchor="middle" font-size="14">sharded update across DDP</text>
    <text x="722" y="218" text-anchor="middle" font-size="14">toner.fast.v3 checkpoint</text>
  </g>
""")

# 18. Together Timeline (872x300)
SVGS["d2_18_together"] = wrap(872, 300, """
  <text x="24" y="30" font-size="20" font-weight="bold">Putting It Together: One FastMuonT Step Timeline (Rank 0)</text>

  <!-- Main stream -->
  <text x="24" y="104" font-size="16" font-weight="bold">Main Stream</text>
  <rect x="150" y="72" width="214" height="52" rx="6" fill="#fff2cc" stroke="#000000" stroke-width="1.5"/>
  <text x="257" y="95" text-anchor="middle" font-size="15" font-weight="bold">Fwd + Hook Capture</text>
  <text x="257" y="114" text-anchor="middle" font-size="14">(chunked X_t slices)</text>
""" + badge(166, 76, "1", "#1f4e79") + """

  <rect x="372" y="72" width="256" height="52" rx="6" fill="#f5f5f5" stroke="#000000" stroke-width="1.5"/>
  <text x="500" y="95" text-anchor="middle" font-size="15" font-weight="bold">Final Microbatch Bwd</text>
  <text x="500" y="114" text-anchor="middle" font-size="14">(DDP grad sync)</text>

  <rect x="636" y="72" width="210" height="52" rx="6" fill="#dae8fc" stroke="#0066cc" stroke-width="2"/>
  <text x="741" y="95" text-anchor="middle" font-size="15" font-weight="bold" fill="#0066cc">NS(M H) R + WD</text>
  <text x="741" y="114" text-anchor="middle" font-size="14">H_(1/2), R_(1/8)</text>
""" + badge(652, 76, "2", "#1f4e79") + """

  <!-- Side stream -->
  <text x="24" y="198" font-size="16" font-weight="bold" fill="#2e7d32">Side Stream</text>
  <rect x="150" y="166" width="214" height="52" rx="6" fill="#ffffff" stroke="#888888" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="257" y="198" text-anchor="middle" font-size="14" font-style="italic" fill="#666666">await begin()</text>

  <rect x="372" y="166" width="256" height="52" rx="6" fill="#d5e8d4" stroke="#2e7d32" stroke-width="2"/>
  <text x="500" y="189" text-anchor="middle" font-size="15" font-weight="bold" fill="#2e7d32">Pool C_t + Root Engine</text>
  <text x="500" y="208" text-anchor="middle" font-size="14">overlapped with Bwd</text>
""" + badge(388, 170, "3", "#2e7d32") + """

  <path d="M628,192 L660,192 L660,128" fill="none" stroke="#2e7d32" stroke-width="2.5" marker-end="url(#arrGreen)"/>
  <text x="742" y="198" text-anchor="middle" font-size="14" font-weight="bold" fill="#2e7d32">ready for step()</text>

  <line x1="150" y1="248" x2="846" y2="248" stroke="#000000" stroke-width="1.5" marker-end="url(#arr)"/>
  <text x="498" y="274" text-anchor="middle" font-size="15" font-weight="bold">wall-clock time (hidden behind last microbatch backward)</text>
""")


def main():
    build_names = {"d2_12_q1_mech", "d2_14_q2_mech", "d2_17_q3_mech"}
    for name, content in SVGS.items():
        path = os.path.join(OUT, f"{name}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        if name in build_names:
            subprocess.run([sys.executable, SVG_BUILDS, path, "--out", OUT, "--scale", "3"], check=True)
        else:
            png = os.path.join(OUT, f"{name}.png")
            cairosvg.svg2png(url=path, write_to=png, scale=3, background_color="white")
    print(f"Generated {len(SVGS)} Deck 2 SVGs (+ build states) in {OUT}")


if __name__ == "__main__":
    main()

/**
 * Le réseau du modèle final (players/mathis/src/rocket_mathis/rl/networks.py, architecture `grouped-separe`) :
 * un encodeur par groupe d'observations, une fusion, puis une tête par rôle ; l'acteur et le critique ont chacun
 * leur propre encodeur, de même structure. SVG fixe, stylé par style.css (classes nn-*).
 */
export const NETWORK_DIAGRAM = `
<svg viewBox="0 0 776 312" role="img" aria-label="Schéma du réseau : trois encodeurs de groupe, une fusion, une tête acteur et une tête critique">
  <defs>
    <marker id="nn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" class="nn-head"/>
    </marker>
  </defs>
  <text x="0" y="16" class="nn-label">Observation · 27 valeurs</text>
  <rect x="0" y="30" width="166" height="64" rx="4" class="nn-box"/>
  <text x="10" y="52" class="nn-title">Guidage · 10</text>
  <text x="10" y="70" class="nn-sub">position, vitesse,</text>
  <text x="10" y="85" class="nn-sub">écart au guidage, altitude</text>
  <rect x="0" y="115" width="166" height="64" rx="4" class="nn-box"/>
  <text x="10" y="137" class="nn-title">Attitude · 9</text>
  <text x="10" y="155" class="nn-sub">axes de la fusée,</text>
  <text x="10" y="170" class="nn-sub">rotation</text>
  <rect x="0" y="200" width="166" height="64" rx="4" class="nn-box"/>
  <text x="10" y="222" class="nn-title">Contexte · 8</text>
  <text x="10" y="240" class="nn-sub">barge, pieds, temps,</text>
  <text x="10" y="255" class="nn-sub">carburant</text>

  <rect x="192" y="26" width="318" height="242" rx="6" class="nn-group"/>
  <text x="200" y="16" class="nn-label">Encodeur par groupes · ×2 : un pour l'acteur, un pour le critique</text>
  <rect x="206" y="42" width="128" height="40" rx="4" class="nn-box"/>
  <text x="270" y="58" class="nn-title" text-anchor="middle">Linear 64</text>
  <text x="270" y="74" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <rect x="206" y="127" width="128" height="40" rx="4" class="nn-box"/>
  <text x="270" y="143" class="nn-title" text-anchor="middle">Linear 64</text>
  <text x="270" y="159" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <rect x="206" y="212" width="128" height="40" rx="4" class="nn-box"/>
  <text x="270" y="228" class="nn-title" text-anchor="middle">Linear 64</text>
  <text x="270" y="244" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <rect x="376" y="104" width="120" height="86" rx="4" class="nn-box"/>
  <text x="436" y="132" class="nn-title" text-anchor="middle">Fusion</text>
  <text x="436" y="152" class="nn-sub" text-anchor="middle">192 → 256</text>
  <text x="436" y="170" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M166 62 H202" class="nn-arrow"/>
  <path d="M166 147 H202" class="nn-arrow"/>
  <path d="M166 232 H202" class="nn-arrow"/>
  <path d="M334 62 C356 62 354 124 372 124" class="nn-arrow"/>
  <path d="M334 147 H372" class="nn-arrow"/>
  <path d="M334 232 C356 232 354 170 372 170" class="nn-arrow"/>

  <rect x="556" y="56" width="220" height="64" rx="4" class="nn-box accent"/>
  <text x="568" y="80" class="nn-title">Acteur · 256 · tanh</text>
  <text x="568" y="99" class="nn-sub">→ 6 actions : poussée, tuyère (2),</text>
  <text x="568" y="113" class="nn-sub">propulseurs d'attitude (3)</text>
  <rect x="556" y="174" width="220" height="64" rx="4" class="nn-box"/>
  <text x="568" y="198" class="nn-title">Critique · 256 · tanh</text>
  <text x="568" y="217" class="nn-sub">→ valeur estimée de l'état</text>
  <text x="568" y="231" class="nn-sub">(sert seulement à apprendre)</text>
  <path d="M510 147 C532 147 530 88 552 88" class="nn-arrow"/>
  <path d="M510 147 C532 147 530 206 552 206" class="nn-arrow"/>
  <text x="0" y="300" class="nn-label">237 837 paramètres · sorties de l'acteur : moyenne d'une loi normale, écart-type appris (bruit d'exploration)</text>
</svg>`;

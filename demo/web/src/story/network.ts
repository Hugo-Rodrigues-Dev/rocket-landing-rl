/**
 * Le réseau du modèle final (players/mathis/src/rocket_mathis/rl/networks.py, architecture `grouped-separe`) :
 * les mêmes observations entrent dans deux réseaux de même structure, sans aucun poids partagé. Chacun a ses
 * encodeurs par groupe d'observations et sa fusion ; l'un finit par la tête de l'acteur, l'autre par celle du
 * critique. SVG fixe, stylé par style.css (classes nn-*).
 */
export const NETWORK_DIAGRAM = `
<svg viewBox="0 0 776 372" role="img" aria-label="Schéma du réseau : trois groupes d'observations entrent dans deux réseaux séparés, celui de l'acteur et celui du critique ; chacun a un encodeur par groupe, une fusion et une tête">
  <defs>
    <marker id="nn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" class="nn-head"/>
    </marker>
  </defs>
  <text x="0" y="96" class="nn-label">Observation · 27 valeurs</text>
  <rect x="0" y="104" width="150" height="52" rx="4" class="nn-box"/>
  <text x="10" y="125" class="nn-title">Guidage · 10</text>
  <text x="10" y="143" class="nn-sub">position, vitesse</text>
  <rect x="0" y="161" width="150" height="52" rx="4" class="nn-box"/>
  <text x="10" y="182" class="nn-title">Attitude · 9</text>
  <text x="10" y="200" class="nn-sub">axes, rotation</text>
  <rect x="0" y="218" width="150" height="52" rx="4" class="nn-box"/>
  <text x="10" y="239" class="nn-title">Contexte · 8</text>
  <text x="10" y="257" class="nn-sub">barge, pieds, carburant</text>
  <rect x="222" y="8" width="416" height="164" rx="6" class="nn-group"/>
  <text x="232" y="26" class="nn-label">Réseau de l'acteur</text>
  <path d="M150 130 C192 130 190 53 228 53" class="nn-arrow"/>
  <rect x="232" y="36" width="134" height="34" rx="4" class="nn-box"/>
  <text x="299" y="51" class="nn-title" text-anchor="middle">Guidage · 10 → 64</text>
  <text x="299" y="64" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M150 187 C192 187 190 99 228 99" class="nn-arrow"/>
  <rect x="232" y="82" width="134" height="34" rx="4" class="nn-box"/>
  <text x="299" y="97" class="nn-title" text-anchor="middle">Attitude · 9 → 64</text>
  <text x="299" y="110" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M150 244 C192 244 190 145 228 145" class="nn-arrow"/>
  <rect x="232" y="128" width="134" height="34" rx="4" class="nn-box"/>
  <text x="299" y="143" class="nn-title" text-anchor="middle">Contexte · 8 → 64</text>
  <text x="299" y="156" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M366 53 C378 53 376 84 386 84" class="nn-arrow"/>
  <path d="M366 99 H386" class="nn-arrow"/>
  <path d="M366 145 C378 145 376 114 386 114" class="nn-arrow"/>
  <rect x="390" y="62" width="112" height="74" rx="4" class="nn-box"/>
  <text x="446" y="86" class="nn-title" text-anchor="middle">Fusion</text>
  <text x="446" y="104" class="nn-sub" text-anchor="middle">192 → 256</text>
  <text x="446" y="120" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M502 99 H522" class="nn-arrow"/>
  <rect x="526" y="74" width="100" height="50" rx="4" class="nn-box"/>
  <text x="576" y="95" class="nn-title" text-anchor="middle">Tête · 256</text>
  <text x="576" y="112" class="nn-sub" text-anchor="middle">tanh</text>
  <path d="M626 99 H646" class="nn-arrow"/>
  <rect x="650" y="67" width="126" height="64" rx="4" class="nn-box accent"/>
  <text x="660" y="88" class="nn-title">6 actions</text>
  <text x="660" y="106" class="nn-sub">poussée, tuyère ×2,</text>
  <text x="660" y="120" class="nn-sub">propulseurs ×3</text>
  <rect x="222" y="184" width="416" height="164" rx="6" class="nn-group"/>
  <text x="232" y="202" class="nn-label">Réseau du critique</text>
  <path d="M150 130 C192 130 190 229 228 229" class="nn-arrow"/>
  <rect x="232" y="212" width="134" height="34" rx="4" class="nn-box"/>
  <text x="299" y="227" class="nn-title" text-anchor="middle">Guidage · 10 → 64</text>
  <text x="299" y="240" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M150 187 C192 187 190 275 228 275" class="nn-arrow"/>
  <rect x="232" y="258" width="134" height="34" rx="4" class="nn-box"/>
  <text x="299" y="273" class="nn-title" text-anchor="middle">Attitude · 9 → 64</text>
  <text x="299" y="286" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M150 244 C192 244 190 321 228 321" class="nn-arrow"/>
  <rect x="232" y="304" width="134" height="34" rx="4" class="nn-box"/>
  <text x="299" y="319" class="nn-title" text-anchor="middle">Contexte · 8 → 64</text>
  <text x="299" y="332" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M366 229 C378 229 376 260 386 260" class="nn-arrow"/>
  <path d="M366 275 H386" class="nn-arrow"/>
  <path d="M366 321 C378 321 376 290 386 290" class="nn-arrow"/>
  <rect x="390" y="238" width="112" height="74" rx="4" class="nn-box"/>
  <text x="446" y="262" class="nn-title" text-anchor="middle">Fusion</text>
  <text x="446" y="280" class="nn-sub" text-anchor="middle">192 → 256</text>
  <text x="446" y="296" class="nn-sub" text-anchor="middle">LayerNorm · SiLU</text>
  <path d="M502 275 H522" class="nn-arrow"/>
  <rect x="526" y="250" width="100" height="50" rx="4" class="nn-box"/>
  <text x="576" y="271" class="nn-title" text-anchor="middle">Tête · 256</text>
  <text x="576" y="288" class="nn-sub" text-anchor="middle">tanh</text>
  <path d="M626 275 H646" class="nn-arrow"/>
  <rect x="650" y="243" width="126" height="64" rx="4" class="nn-box"/>
  <text x="660" y="264" class="nn-title">Valeur de l'état</text>
  <text x="660" y="282" class="nn-sub">sert seulement</text>
  <text x="660" y="296" class="nn-sub">à apprendre</text>
  <text x="0" y="368" class="nn-label">237 837 paramètres, aucun partagé entre l'acteur et le critique · l'acteur apprend aussi l'amplitude de son bruit d'exploration</text>
</svg>`;

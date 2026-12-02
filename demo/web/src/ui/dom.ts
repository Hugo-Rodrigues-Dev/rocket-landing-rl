/** Crée un élément, avec sa classe et son texte, et l'ajoute à `parent`. */
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  parent?: HTMLElement,
  text = "",
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  e.className = className;
  if (text) e.textContent = text;
  parent?.appendChild(e);
  return e;
}

/** Écrit un texte seulement s'il a changé : pas de travail de mise en page à chaque image. */
export function setText(e: HTMLElement, text: string): void {
  if (e.textContent !== text) e.textContent = text;
}

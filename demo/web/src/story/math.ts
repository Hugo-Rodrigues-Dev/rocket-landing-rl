/**
 * Formules de la présentation, en MathML : le navigateur les compose lui-même (comme LaTeX), sans bibliothèque.
 * Quelques briques suffisent pour écrire les formules lisiblement dans story.ts.
 */
const tag = (name: string, ...children: string[]) => `<${name}>${children.join("")}</${name}>`;

export const mi = (x: string) => tag("mi", x);
export const mn = (x: string) => tag("mn", x);
export const mo = (x: string) => tag("mo", x);
export const row = (...xs: string[]) => tag("mrow", ...xs);
export const sub = (base: string, index: string) => tag("msub", base, index);
export const sup = (base: string, exp: string) => tag("msup", base, exp);
export const frac = (num: string, den: string) => tag("mfrac", num, den);
export const sqrt = (...xs: string[]) => tag("msqrt", ...xs);
export const text = (x: string) => tag("mtext", x);
export const paren = (...xs: string[]) => row(mo("("), ...xs, mo(")"));
export const norm = (...xs: string[]) => row(mo("‖"), ...xs, mo("‖"));
export const hat = (x: string) => `<mover accent="true">${x}<mo>^</mo></mover>`;

/** Accolade de cas : [expression, condition][]. */
export function cases(rows: [string, string][]): string {
  const lines = rows.map(([e, c]) => tag("mtr", tag("mtd", e), tag("mtd", row(text(" "), c))));
  return row(mo("{"), `<mtable columnalign="left left">${lines.join("")}</mtable>`);
}

/** Formule en bloc. */
export const math = (...xs: string[]) => `<math displaystyle="true">${xs.join("")}</math>`; // en ligne, calé à gauche

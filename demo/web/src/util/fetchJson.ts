/** Charge un JSON ; `what` nomme la ressource dans le message d'erreur. */
export async function fetchJson<T>(url: string, what: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${what} introuvable : ${url}`);
  return (await response.json()) as T;
}

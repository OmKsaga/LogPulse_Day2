/**
 * Same masking as logpulse/llm/redact.py `redact_text`, applied to everything the dashboard receives, so raw IPs,
 * tokens and request ids never reach the screen even if an API route forgets to redact. Id fields
 * (`*_id`, `*_ids`, graph `source`/`target`/`node_id`) are left intact so citations still resolve.
 */
const UUID_BODY = "[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}";
const OCTET = "(?:25[0-5]|2[0-4]\\d|1\\d{2}|[1-9]?\\d)";

const BEARER = /\bbearer([ \t]+)[A-Za-z0-9._~+/=-]+/gi;
const SECRET_ASSIGNMENT =
  /(\b(?:password|passwd|pwd|api[_-]?key|client[_-]?secret|(?:access|refresh)[_-]?token|aws[_-]?(?:secret[_-]?)?access[_-]?key)["']?[ \t]*[:=][ \t]*)("(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s,;}\]"']+)/gi;
const JWT = /\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b/g;
const AWS_ACCESS_KEY = /\b(?:AKIA|ASIA)[A-Z0-9]{16}\b/g;
const REQUEST_ID = new RegExp(`\\breq-${UUID_BODY}\\b`, "gi");
const UUID = new RegExp(`\\b${UUID_BODY}\\b`, "gi");
const HEX_ID = /(?<![\w])[\da-f]{32}(?![\w])/gi;
const IPV4 = new RegExp(`(?<![\\w.])${OCTET}(?:\\.${OCTET}){3}(?!\\w|\\.\\d)`, "g");

export function redactText(text: string): string {
  return text
    .replace(BEARER, "Bearer$1<SECRET>")
    .replace(SECRET_ASSIGNMENT, (_m, key: string, value: string) => {
      const q = value[0] === '"' || value[0] === "'" ? value[0] : "";
      return `${key}${q}<SECRET>${q}`;
    })
    .replace(JWT, "<SECRET>")
    .replace(AWS_ACCESS_KEY, "<SECRET>")
    .replace(REQUEST_ID, "<REQ>")
    .replace(UUID, "<UUID>")
    .replace(HEX_ID, "<ID>")
    .replace(IPV4, "<IP>");
}

const ID_KEY = /(^|_)ids?$/;
const KEEP_KEYS = new Set(["source", "target", "node_id"]);

export function redactDeep<T>(data: T, key = ""): T {
  if (ID_KEY.test(key) || KEEP_KEYS.has(key)) return data;
  if (typeof data === "string") return redactText(data) as T;
  if (Array.isArray(data)) return data.map((x) => redactDeep(x, key)) as T;
  if (data && typeof data === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(data as Record<string, unknown>)) out[k] = redactDeep(v, k);
    return out as T;
  }
  return data;
}

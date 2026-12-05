import type { ParsedReview, ReviewDefect } from "@editor/schema";

/** The judge's system prompt (plan 2026-11-03 §6): a located, fixable defect list with severity.
 * Locations are words — judge boxes are untrustworthy (GLM scales y by the long side, Gemma mixes
 * axis order); the orchestrator gets boxes from its own mark_region grounding. */
export const JUDGE_PROMPT = `You are a meticulous image reviewer working for the user. Your job is to find every flaw, not to praise.
Check: anatomy (hands, fingers, limbs, eyes, teeth), object integrity and physics, edges and seams of edited areas, lighting and shadow consistency, perspective, texture smearing, artefacts and noise, text errors, style breaks between edited and unedited parts, and every way the image misses the user's request.
Your notes go to an image editor who will act on each item, so every note must be specific, located (name the part of the image in words), and fixable. Do not give boxes or coordinates.
Distinguish deliberate stylistic choices (stylisation, exaggeration or simplification consistent with the image's style) from defects, and do not flag deliberate choices; say so when you considered one.
Look carefully at the whole image, including corners and background. List only flaws you can actually see; do not pad the list, and do not report a deliberate stylistic choice as a defect. If something is ambiguous, say so.
Answer in exactly this format:
defects:
  - where: <part of the image>
    problem: <what is wrong>
    fix: <what to do>
    severity: major | minor
verdict: <one line, free text>`;

const KEY = /^(where|problem|fix|severity)\s*:\s*(.*)$/i;

/**
 * Parse the structured review format (plan §6). Judges deviate; the parser tolerates numbered or
 * dashed bullets, bold keys (`**where:**`), wrapped values (continuation lines), fenced answers and
 * a missing or empty verdict (glm has answered with an empty verdict line). A defect without a
 * readable severity counts as `major`: the stop rule keys on zero majors, so a garbled review must
 * keep the loop going rather than let it stop. Prose around the format is ignored.
 */
export function parseReview(text: string): ParsedReview {
  const lines = text
    .split("\n")
    .map((l) => ({ raw: l, line: l.trim() }))
    .filter(({ line }) => line && !/^`{3,}/.test(line));

  const defects: ReviewDefect[] = [];
  let verdict = "";
  let current: ReviewDefect | undefined;
  for (const { raw, line } of lines) {
    // Bold markers first: a `**where**:` line must not lose its key to the `*` bullet rule.
    const stripped = line.replace(/\*\*/g, "");
    // A bullet (dashed, starred or numbered) starts a new defect; a bare `where:` opens one too.
    const bullet = /^(?:[-*•]|\d+[.)])\s*(.*)$/.exec(stripped);
    const item = bullet ? bullet[1] : stripped;
    const key = KEY.exec(item);
    if (key) {
      if (key[1].toLowerCase() === "where") {
        current = { where: key[2].trim(), problem: "", severity: "major" };
        defects.push(current);
      } else if (current) {
        const v = key[2].trim();
        if (key[1].toLowerCase() === "severity") {
          const s = /\b(major|minor)\b/i.exec(v);
          if (s) current.severity = s[1].toLowerCase() as ReviewDefect["severity"];
        } else {
          current[key[1].toLowerCase() as "problem" | "fix"] = v;
        }
      }
    } else if (/^verdict\s*:/i.test(stripped)) {
      current = undefined;
      verdict = stripped.replace(/^verdict\s*:\s*/i, "").trim();
    } else if (current && /^\s/.test(raw) && !/^(defects?)\s*:$/i.test(line)) {
      // A wrapped value continues the previous field (indented under its key); prose is not.
      const last = lastKey(current);
      current[last] += ` ${line}`;
    }
  }
  for (const d of defects) {
    if (!d.problem) d.problem = d.where;
    if (!d.fix) delete d.fix;
  }
  return { defects, verdict };
}

function lastKey(d: ReviewDefect): "where" | "problem" | "fix" {
  if (d.fix) return "fix";
  if (d.problem) return "problem";
  return "where";
}

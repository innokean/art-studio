/**
 * HTTPS for the studio with a self-signed certificate, so browsers on other machines allow the microphone.
 * The certificate is made once with openssl and kept in the studio data directory (`tls/`); accept it in the
 * browser, or trust `tls/cert.pem` on the client machine.
 */
import { execFileSync } from "node:child_process";
import { X509Certificate } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync } from "node:fs";
import { isIP } from "node:net";
import { hostname, networkInterfaces } from "node:os";
import { join } from "node:path";

export interface Tls {
  key: Buffer;
  cert: Buffer;
  certFile: string;
  /** SHA-256 fingerprint, to compare with what the browser shows before accepting. */
  fingerprint: string;
}

const anyAddress = (host: string) => host === "0.0.0.0" || host === "::" || host === "";

/** The studio's certificate for `host`, made when missing, expired or not valid for `host`. */
export function selfSignedTls(dataDir: string, host: string): Tls {
  const dir = join(dataDir, "tls");
  const certFile = join(dir, "cert.pem");
  const keyFile = join(dir, "key.pem");
  const usable = () => {
    if (!existsSync(certFile) || !existsSync(keyFile)) return false;
    const x = new X509Certificate(readFileSync(certFile));
    const forHost = anyAddress(host) || (isIP(host) ? x.checkIP(host) : x.checkHost(host)) !== undefined;
    return forHost && Date.parse(x.validTo) > Date.now() + 86_400_000;
  };
  if (!usable()) {
    // Every name and address this machine has now, so the studio is reachable by any of them.
    const dns = new Set(["localhost", hostname()]);
    const ips = new Set(["127.0.0.1", "::1"]);
    for (const list of Object.values(networkInterfaces())) for (const a of list ?? []) if (!a.internal) ips.add(a.address.split("%")[0]!);
    if (!anyAddress(host)) (isIP(host) ? ips : dns).add(host);
    const san = [...[...dns].map((d) => `DNS:${d}`), ...[...ips].map((ip) => `IP:${ip}`)].join(",");
    mkdirSync(dir, { recursive: true });
    execFileSync("openssl", [
      "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "825",
      "-subj", `/CN=${hostname()} studio`,
      "-addext", `subjectAltName=${san}`,
      "-addext", "basicConstraints=critical,CA:FALSE",
      "-addext", "keyUsage=critical,digitalSignature",
      "-addext", "extendedKeyUsage=serverAuth",
      "-keyout", `${keyFile}.tmp`, "-out", `${certFile}.tmp`,
    ], { stdio: "pipe" });
    chmodSync(`${keyFile}.tmp`, 0o600);
    renameSync(`${keyFile}.tmp`, keyFile);
    renameSync(`${certFile}.tmp`, certFile);
  }
  const cert = readFileSync(certFile);
  return { key: readFileSync(keyFile), cert, certFile, fingerprint: new X509Certificate(cert).fingerprint256 };
}

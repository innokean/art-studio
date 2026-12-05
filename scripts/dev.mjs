// Both front-end launchers use the separately managed backend.
import { main } from "./start.ts";

main(true).catch((error) => {
  console.error(`dev: ${error.message}`);
  process.exitCode = 1;
});

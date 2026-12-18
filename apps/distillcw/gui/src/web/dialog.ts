// Web build: stands in for @tauri-apps/plugin-dialog. The browser gives a File, not a path: it
// is kept here under its name, which the window then passes back as the "path".

const files = new Map<string, File>();

export function fileByName(name: string): File | undefined {
  return files.get(name);
}

export function open(_opts?: unknown): Promise<string | null> {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.wav,audio/*';
    input.onchange = () => {
      const f = input.files?.[0];
      if (!f) return resolve(null);
      files.set(f.name, f);
      resolve(f.name);
    };
    input.oncancel = () => resolve(null);
    input.click();
  });
}

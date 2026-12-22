use std::path::PathBuf;

fn main() {
    embuild::espidf::sysenv::output();

    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // the partition table, by absolute path (esp-idf resolves it from its own build dir)
    let gen = dir.join("sdkconfig.gen.defaults");
    let body = format!("CONFIG_PARTITION_TABLE_CUSTOM_FILENAME=\"{}\"\n", dir.join("partitions.csv").display());
    if std::fs::read_to_string(&gen).ok().as_deref() != Some(body.as_str()) {
        std::fs::write(&gen, body).unwrap();
    }

    // the model blob built in (scripts/export_tiny.py): S1b, the released one, kept in git;
    // DISTILLCW_BLOB overrides
    println!("cargo:rerun-if-env-changed=DISTILLCW_BLOB");
    let blob = std::env::var("DISTILLCW_BLOB")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dir.join("../../models/s3/s1b/s1b.dcwt"));
    let blob = blob.canonicalize().unwrap_or_else(|_| panic!("model blob {} not found (DISTILLCW_BLOB)", blob.display()));
    println!("cargo:rerun-if-changed={}", blob.display());
    println!("cargo:rustc-env=DISTILLCW_BLOB_PATH={}", blob.display());
    // its name on the screen: the file name without .dcwt
    println!("cargo:rustc-env=DISTILLCW_MODEL={}", blob.file_stem().unwrap().to_string_lossy());
}

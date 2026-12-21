// macOS: the library's install name is @rpath/libdistillcw.dylib (by default it was the build
// directory's absolute path, which a program linked against it would look for at run time).
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libdistillcw.dylib");
    }
}

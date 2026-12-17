use std::{fs::File, io, path::Path};

pub fn open_input(path: impl AsRef<Path>) -> io::Result<File> {
    let path = path.as_ref();
    File::open(path).map_err(|e| path_error(path, "open input", e))
}

pub fn path_error(path: &Path, operation: &str, error: io::Error) -> io::Error {
    let hint = match error.kind() {
        io::ErrorKind::AlreadyExists => " Choose a new output path.",
        io::ErrorKind::NotFound if operation == "create output" => " Check that the output directory exists.",
        io::ErrorKind::NotFound => " Check the filename and directory.",
        io::ErrorKind::PermissionDenied => {
            " Check permissions and whether another application has locked the file."
        }
        _ => "",
    };
    io::Error::new(
        error.kind(),
        format!("cannot {operation} {path:?}: {error}.{hint}"),
    )
}

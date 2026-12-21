"""Diagnostic observer only, around an unmodified command. The same transport is used in R21."""
from edit21 import *
def observe(s):
    marker='                    let span = complete(&cb)?;'
    assert s.count(marker)==1
    return rep(s,marker,"""                    #[cfg(feature = "bench-linear")]
                    if std::env::var("NB_PROGRESS_BANDS").as_deref() == Ok("1") {
                        eprintln!("R21_BEGIN {} {} {} {} {} {}", i, pass, phase, first_row, height, std::process::id());
                    }
"""+marker+"""
                    #[cfg(feature = "bench-linear")]
                    if std::env::var("NB_PROGRESS_BANDS").as_deref() == Ok("1") {
                        eprintln!("R21_END {} {} {} {} {} {} {:.6}", i, pass, phase, first_row, height, std::process::id(), (span[1]-span[0])*1000.);
                    }""")
edit('candidate','record',{'crates/neoblender-render/src/huge/instanced.rs':observe})

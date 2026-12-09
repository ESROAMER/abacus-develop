"""Build the oneMKL ILP64 bridge from ABACUS's existing Fortran/C declarations.

Only simple extern "C" prototypes in the connector headers are accepted. Integer
arrays and outputs have explicit LAPACK/ScaLAPACK contracts below; unknown
integer argument names must be classified before a new interface can be built.
"""
import argparse
import re
from pathlib import Path


def abi_types(params):
    return [t.replace("const ", "") for t, _ in params]


def declarations(headers):
    routines = {}
    for header in headers:
        source = re.sub(r"//[^\n]*|/\*.*?\*/", "", header.read_text(), flags=re.S)
        blocks = re.findall(r'extern\s+"C"\s*\{([^{}]*)\}', source)
        if header.parent.name == "module_genelpa":
            blocks = [source.replace("double _Complex", "std::complex<double>")]
        for block in blocks:
            block = re.sub(r"^\s*#.*$", "", block, flags=re.M)
            for statement in block.split(";"):
                if not statement.strip():
                    continue
                match = re.fullmatch(r"\s*(\w+)\s+(\w+)\s*\(([^()]*)\)\s*", statement, re.S)
                if not match:
                    raise ValueError(f"{header}: unsupported prototype {statement.strip()}")
                result, name, arguments = match.groups()
                if name.startswith("cpack_") or name in ("Csys2blacs_handle", "Cblacs2sys_handle"):
                    continue
                params = []
                for arg in arguments.split(","):
                    arg = re.sub(r"\s+", " ", arg.strip()).replace(" *", "*")
                    item = re.fullmatch(r"(.+?(?:\*|\s))\s*(\w+)", arg)
                    if not item:
                        raise ValueError(f"{name}: unsupported parameter {arg}")
                    typ, param = item.groups()
                    typ = re.sub(r"\*\s*const$", "*", typ.strip()).replace("int const", "const int")
                    if not re.fullmatch(r"(const )?(int|char|float|double|std::complex<(float|double)>)\*?", typ):
                        raise ValueError(f"{name}: unsupported parameter type {typ}")
                    params.append((typ, param.lower()))
                if name in routines:
                    old_result, old = routines[name]
                    if old_result != result or abi_types(old) != abi_types(params):
                        raise ValueError(f"{header}: inconsistent binary signature for {name}")
                else:
                    routines[name] = result, params
    return routines

# LAPACK INTEGER scalars that are read-only, including those in older headers
# that omit const. Arrays, in/out arguments and result counts are handled below.
INPUT = set("""n m k l lda ldb ldc ldz ldvl ldvr incx incy itype il iu
    lwork lrwork liwork nrhs ispec n1 n2 n3 n4 ia ja ib jb ic jc ix jx iy jy
    iz jz ictxt icontxt iproc srcproc nprocs nb mb irsrc icsrc lld""".split())


def wide(typ):
    return re.sub(r"\bint\b", "MKL_INT", typ)


def prototype(result, name, params):
    return f"{result} {name}(" + ", ".join(f"{t} {p}" for t, p in params) + ")"


def interface(name, result, params):
    """Return the native overload and the implementation of the legacy entry."""
    names = {p for _, p in params}
    selected = name.endswith(("evx_", "gvx_"))
    parallel = name.startswith("p")
    pre, args, post = [], [], []
    query_terms = [f"*{p} == -1" for p in ("lwork", "lrwork", "liwork") if p in names]
    if query_terms and names & {"ipiv", "iwork", "ifail", "iclustr"}:
        pre.append("const bool query = " + " || ".join(query_terms) + ";")
    for typ, p in params:
        if typ == "int" or "int" not in typ:
            args.append(p)
            continue
        var = "wide_" + p
        # Each buffer specifies when its input or output is defined by LAPACK.
        init = None
        write = None
        count = None
        matrix = None
        if p in {"a", "usermap"}:
            layout = ("nprow", "npcol", "ldumap") if p == "usermap" else ("m", "n", "lda")
            matrix = "Layout(" + ", ".join(layout) + ")"
            init = name != "Cigebr2d"
            write = name in ("Cigebr2d", "Cigsum2d")
        elif p in {"ptrmyblock", "ptrmynewblock"}:
            src = p == "ptrmyblock"
            desc, i, j = ("ma", "ia", "ja") if src else ("mb", "ib", "jb")
            matrix = f"local_block({desc}, {i}, {j}, m, n)"
            init, write = src, not src
        elif p == "val" and name == "Cblacs_get":
            pre.append(f"MKL_INT {var}[2] = {{-1, -1}};")
            args.append(var)
            post.extend([f"if (what != 1 || {var}[0] != -1) val[0] = narrow({var}[0]);",
                         f"if (what == 1 && {var}[1] != -1) val[1] = narrow({var}[1]);"])
            continue
        elif p.startswith("desc") or (name.startswith("Cp") and p in {"ma", "mb"}):
            output = name == "descinit_"
            pre.append(f"MKL_INT {var}[9] = {{}};")
            if output:
                post.append(f"if (wide_info == 0) copy_out({var}, 9, {p});")
            else:
                pre.append(f"{var}[0] = 1; // DTYPE for an inactive block-cyclic descriptor")
                pre.append(f"{var}[1] = {p}[1];")
                pre.append(f"if ({var}[1] >= 0) std::copy_n({p}, 9, {var});")
            args.append(var)
            continue
        elif p == "iwork":
            if "liwork" in names:
                count = "query ? 1 : extent(*liwork)"
                write = f"if (wide_info >= 0) {p}[0] = narrow({var}.data()[0]);"
            elif name.endswith("stein_"):
                count = "extent(*n)"
            elif selected:
                count = "query ? 1 : 5 * extent(*n)"
            else:
                raise ValueError(f"{name}: INTEGER workspace length required")
        elif p == "ipiv":
            count = ("pivot_size(desca)" if parallel else
                     "extent(std::min(*m, *n))" if name.endswith("getrf_") else "extent(*n)")
            valid = "!query && " if query_terms else ""
            if query_terms:
                count = f"query ? 1 : {count}"
            if name.endswith(("getri_", "getrs_", "sytri_")):
                init = (f"if (!query) " if query_terms else "") + f"std::copy_n({p}, {var}.size(), {var}.data());"
            elif name.endswith(("getrf_", "sytrf_", "sysv_", "gesv_")):
                write = f"if ({valid}wide_info >= 0) copy_out({var}.data(), {var}.size(), {p});"
            else:
                raise ValueError(f"{name}: pivot direction required")
        elif p in {"isplit", "iblock"} and name.endswith("stein_"):
            count = "extent(std::min(*n, *m))" if p == "iblock" else "extent(*n)"
            # Only splits up to the block containing the last requested vector are needed.
            used = "extent(*m)" if p == "iblock" else "(*m > 0 && *m <= *n ? extent(iblock[*m - 1]) : 0)"
            init = f"std::copy_n({p}, std::min({var}.size(), {used}), {var}.data());"
        elif p in {"ifail", "iclustr"}:
            if selected:
                length = "cluster_size(desca)" if p == "iclustr" else "extent(*n)"
                count = f"query || !vectors(*jobz) ? 1 : {length}"
                used = f"{var}.size()" if parallel else "extent(wide_m)"
                write = f"if (!query && vectors(*jobz) && wide_info >= 0) copy_out({var}.data(), {used}, {p});"
            elif name.endswith("stein_") and p == "ifail":
                count = "extent(*m)"
                write = f"if (wide_info >= 0) copy_out({var}.data(), extent(*m), {p});"
            else:
                raise ValueError(f"{name}: output array length required")
        elif (p in {"info", "nz", "myid", "myprow", "mypcol", "prow", "pcol"} or
              (selected and p == "m") or (name == "Cblacs_gridinfo" and p in {"nprow", "npcol"}) or
              (name == "Cblacs_pinfo" and p == "nprocs") or
              (name in ("Cblacs_gridmap", "Cblacs_gridinit") and p == "icontxt")):
            value = "*icontxt" if p == "icontxt" else "0"
            pre.append(f"MKL_INT {var} = {value};")
            args.append("&" + var)
            post.append(f"*{p} = narrow({var});")
            continue
        elif p in INPUT:
            args.append(f"Input({p})")
            continue
        else:
            raise ValueError(f"{name}: classify INTEGER argument {p}")
        if matrix:
            pre.append(f"IntegerMatrix {var}({matrix});")
            if init:
                pre.append(f"{var}.read({p});")
            if write:
                post.append(f"{var}.write({p});")
        else:
            pre.append(f"IntegerBuffer {var}({count});")
            if init:
                pre.append(init)
            if write:
                post.append(write)
        args.append(f"{var}.data()")
    wide_params = [(wide(t), p) for t, p in params]
    native = 'extern "C" ' + prototype(wide(result), name, wide_params) + ";"
    call = name + "(" + ", ".join(args) + ")"
    if name in ("cdotc_", "zdotc_"):
        # ABACUS exposes the result as its last argument. CBLAS has this ABI
        # for both Intel and GNU complex return conventions.
        call = f"cblas_{name[:-1]}_sub(*n, zx, *incx, zy, *incy, result)"
    body = pre + [call + ";" if result == "void" else f"return {'narrow(' + call + ')' if result == 'int' else call};"] + post
    wrapper = 'extern "C" ' + prototype(result, "abacus_i32_" + name, params)
    wrapper += "\n{\n" + "\n".join("    " + line for line in body) + "\n}\n"
    return native, wrapper


def write_if_changed(path, content):
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    base = args.source / "source_base"
    external = base / "module_external"
    container = base / "module_container/base/third_party"
    groups = {"serial": [external/"blas_connector.h", external/"lapack_connector.h",
                         container/"blas.h", container/"lapack.h"]}
    if args.mpi:
        elpa = args.source / "source_hsolver/module_genelpa"
        groups["cluster"] = [external/"blacs_connector.h", external/"scalapack_connector.h",
                             elpa/"cblacs.h", elpa/"pblas.h", elpa/"scalapack.h"]
    write_if_changed(args.output/"inputs.txt", "\n".join(str(h.resolve()) for group in groups.values() for h in group) + "\n")
    bindings = []
    overloads = []
    for group, headers in groups.items():
        decls = []
        wrappers = []
        for name, (result, params) in declarations(headers).items():
            native, wrapper = interface(name, result, params)
            if name not in ("cdotc_", "zdotc_"):
                decls.append(native)
            wrappers.append(wrapper)
            bindings.append(f"#define {name} abacus_i32_{name}")
            if name not in ("cdotc_", "zdotc_"):
                signature = prototype(wide(result), "abacus_i32_" + name, [(wide(t), p) for t,p in params])
                arguments = ", ".join(p for _, p in params)
                overloads.extend([native, f"inline {signature} {{ return {name}({arguments}); }}"])
        code = "#include <complex>\n#include <mkl_types.h>\n" + "\n".join(decls) + "\n"
        if group == "cluster":
            code += "#define ABACUS_MKL_CLUSTER\n"
        code += '#include "mkl_integer.h"\n'
        code += "\n".join(wrappers)
        write_if_changed(args.output / f"abacus_mkl_{group}.cpp", code)
    # Redirection is confined to application translation units. MKL, ELPA and
    # prebuilt libraries keep their native symbols, including for static links.
    header = ("#ifndef ABACUS_MKL_BINDINGS_H\n#define ABACUS_MKL_BINDINGS_H\n"
              "#include <complex>\n#include <mkl_types.h>\n" +
              "\n".join(overloads + bindings) + "\n#endif\n")
    write_if_changed(args.output/"abacus_mkl_bindings.h", header)


if __name__ == "__main__":
    main()

"""Bounded native-code hints without compiling, importing or copying source."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import engine_map as em


class KernelMapTests(unittest.TestCase):
    def scan(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, code in files.items():
                (root/name).write_text(code, encoding="utf-8")
            report = em.scan(root)
            self.assertNotIn(tmp, json.dumps(report))
            self.assertFalse(report["runtime_verified"])
            return report

    def test_definition_loop_and_use_locations(self):
        src = """static inline void matmul(
    float *secret_out, float *in, const float *w, int n, int d)
{
    #pragma omp parallel for
    for (int i = 0; i < d; i++) {
        float total = 0.0f;
        for (int j = 0; j < n; j++) {
            total += w[i*n+j] *
                     in[j];
        }
        secret_out[i] = total;
    }
}
void run() {
    matmul(y, x, w, 128, 192);
    matmul(z, y, v, 192, 64);
}"""
        result = self.scan({"model.c": src})
        self.assertNotIn("secret", json.dumps(result))
        k, = result["kernels"]
        self.assertEqual((k["path"], k["line"], k["end_line"]), ("model.c", 1, 13))
        self.assertEqual([x["line"] for x in k["calls"]], [15, 16])
        self.assertEqual((k["operation"], k["category"]), ("matmul", "compute"))
        hits = {p["kind"]:p["line"] for p in k["patterns"]}
        self.assertEqual((hits["inner_loop"], hits["row_contiguous_mac"]), (7, 8))
        self.assertIn("尾", k["validation"])
        self.assertTrue(k["hypothesis"])

    def test_unknown_strided_kernel_and_cross_file_call(self):
        src = """template <class T>
void Net::confidentialImpl(T *a, T *b) const {
    for (int r=0;r<32;r++)
      for (int k=0;k<5;k++) total += a[k*32+r]*b[k];
}"""
        data = self.scan({"engine.cpp": src, "main.cc":
                    "void forward() { net.confidentialImpl(x,y); }"})
        kernel, = data["kernels"]
        self.assertEqual(kernel["operation"], "gemv")
        self.assertIn("strided_mac", [p["kind"] for p in kernel["patterns"]])
        self.assertEqual(kernel["calls"], [dict(path="main.cc",line=1)])
        self.assertNotIn("confidential", json.dumps(data))

    def test_non_code_and_prototypes(self):
        src = r'''
void matmul(int);
const char *message = R"TAG(
void rmsnorm() { x++; }
)TAG";
/* void softmax() { expf(x); } */
// void gemm() { dot(x); }
#define DO_THING(x) \
void attention() { call(x); }
void sample() {
    puts("void matmul() { secret(x); }");
}
'''
        self.assertEqual(self.scan({"code.cpp":src, "file.py":"def matmul(): pass"})["kernels"], [])

    def test_partial_map_and_aliases(self):
        for key,op in [("aten::mm","matmul"),("cblas_sgemv","gemv"),("RMS_Norm","rmsnorm"),
                       ("flash_attn","attention"), ("note_matmul_unused",None), (1,None)]:
            self.assertEqual(em.operation_key(key),op)
        src = "void gemm() { use(x); }\n" * 40
        report = self.scan({"large.c":src})
        self.assertEqual(len(report["kernels"]), em.LIMITS["kernels"])
        self.assertGreater(report["coverage"]["skipped"]["kernel_output_limit"],0)
        with patch.dict(em.LIMITS, kernel_tokens=5):
            report = self.scan({"large.c":src})
            self.assertFalse(report["kernels"])
            self.assertTrue(report["coverage"]["skipped"]["kernel_token_limit"])

    def test_no_suggestion_of_contiguous_rows_for_indexed_product(self):
        src = """void matmul(float *a,float *x) {
            for (int i=0;i<n;i++)
                for (int j=0;j<m;j++) sum += a[indices[j]]*x[j];
        }"""
        kernel, = self.scan({"gather.c":src})["kernels"]
        patterns = {p["kind"] for p in kernel["patterns"]}
        self.assertIn("indexed_mac",patterns)
        self.assertNotIn("row_contiguous_mac",patterns)

    def test_backend_dispatch_does_not_claim_the_library_implementation(self):
        src = """void launch() {
    aclnnMatmul(x);
    cblas_sgemm(y);
    cudaMemcpyAsync(z);
}"""
        report = self.scan({"launch.cu":src})
        self.assertEqual([(k["operation"], k["patterns"]) for k in report["kernels"]],
                         [(op,[dict(kind="dispatch",line=n)]) for n,op in
                          enumerate(["matmul","gemm","copy"],start=2)])

    def test_fused_position_and_attention(self):
        src = """void forward(){
            pos_cos = cosf(a); pos_sin = sinf(a);
            float freq = powf(k, head_dim);
            k = state->key_cache + i;
            v = state->value_cache + i;
            softmax(scores, pos + 1);
        }"""
        report = self.scan({"net.h": src})
        self.assertEqual({k["operation"] for k in report["kernels"]}, {"rope","attention"})


if __name__ == "__main__":
    unittest.main()

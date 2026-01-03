import math

import pytest

from micrograd.core import Scalar


class TestScalarBasics:
    def test_scalar_creation(self):
        a = Scalar(5.0)
        assert a.data == 5.0
        assert a.grad == 0.0

    def test_repr(self):
        a = Scalar(3.14)
        assert repr(a) == "Scalar(3.14)"


class TestAddition:
    def test_add_two_scalars(self):
        a = Scalar(3.0)
        b = Scalar(2.0)
        c = a + b
        assert c.data == 5.0

    def test_add_scalar_and_number(self):
        a = Scalar(3.0)
        c = a + 2.0
        assert c.data == 5.0
        assert isinstance(c, Scalar)

    def test_radd_number_and_scalar(self):
        a = Scalar(3.0)
        c = 2.0 + a
        assert c.data == 5.0

    def test_add_backward(self):
        a = Scalar(3.0)
        b = Scalar(2.0)
        c = a + b
        c.backward()

        assert a.grad == 1.0
        assert b.grad == 1.0

    def test_add_backward_chain(self):
        a = Scalar(3.0)
        b = Scalar(2.0)
        c = a + b
        d = c + Scalar(5.0)
        d.backward()

        assert a.grad == 1.0
        assert b.grad == 1.0


class TestMultiplication:
    def test_mul_two_scalars(self):
        a = Scalar(3.0)
        b = Scalar(2.0)
        c = a * b
        assert c.data == 6.0

    def test_mul_scalar_and_number(self):
        a = Scalar(3.0)
        c = a * 2.0
        assert c.data == 6.0

    def test_rmul_number_and_scalar(self):
        a = Scalar(3.0)
        c = 2.0 * a
        assert c.data == 6.0

    def test_mul_backward(self):
        a = Scalar(3.0)
        b = Scalar(2.0)
        c = a * b
        c.backward()

        assert a.grad == 2.0  # dc/da = b
        assert b.grad == 3.0  # dc/db = a

    def test_mul_backward_chain(self):
        a = Scalar(3.0)
        b = Scalar(2.0)
        c = a * b
        d = c * Scalar(4.0)
        d.backward()

        assert a.grad == 2.0 * 4.0  # b * d_out
        assert b.grad == 3.0 * 4.0  # a * d_out


class TestPower:
    def test_pow_basic(self):
        a = Scalar(2.0)
        b = a**3
        assert b.data == 8.0

    def test_pow_fractional(self):
        a = Scalar(4.0)
        b = a**0.5
        assert b.data == 2.0

    def test_pow_backward(self):
        a = Scalar(2.0)
        b = a**3
        b.backward()

        # d/da(a^3) = 3*a^2 = 3*4 = 12
        assert a.grad == 12.0

    def test_pow_backward_chain(self):
        a = Scalar(2.0)
        b = a**2
        c = b * Scalar(3.0)
        c.backward()

        # dc/da = dc/db * db/da = 3 * 2*a = 3 * 4 = 12
        assert a.grad == 12.0


class TestExp:
    def test_exp_basic(self):
        a = Scalar(0.0)
        b = a.exp()
        assert b.data == 1.0

    def test_exp_positive(self):
        a = Scalar(1.0)
        b = a.exp()
        assert abs(b.data - math.e) < 1e-10

    def test_exp_backward(self):
        a = Scalar(1.0)
        b = a.exp()
        b.backward()

        # d/da(e^a) = e^a = e
        assert abs(a.grad - math.e) < 1e-10

    def test_exp_backward_chain(self):
        a = Scalar(0.0)
        b = a.exp()
        c = b * Scalar(2.0)
        c.backward()

        # dc/da = 2 * e^a = 2 * 1 = 2
        assert abs(a.grad - 2.0) < 1e-10


class TestTanh:
    def test_tanh_zero(self):
        a = Scalar(0.0)
        b = a.tanh()
        assert abs(b.data - 0.0) < 1e-10

    def test_tanh_positive(self):
        a = Scalar(1.0)
        b = a.tanh()
        expected = math.tanh(1.0)
        assert abs(b.data - expected) < 1e-10

    def test_tanh_negative(self):
        a = Scalar(-1.0)
        b = a.tanh()
        expected = math.tanh(-1.0)
        assert abs(b.data - expected) < 1e-10

    def test_tanh_backward(self):
        a = Scalar(0.0)
        b = a.tanh()
        b.backward()

        # d/da(tanh(a)) at a=0 is 1 - tanh(0)^2 = 1
        assert abs(a.grad - 1.0) < 1e-10

    def test_tanh_backward_chain(self):
        a = Scalar(1.0)
        b = a.tanh()
        c = b * Scalar(2.0)
        c.backward()

        # dc/da = 2 * (1 - tanh(1)^2)
        tanh_val = math.tanh(1.0)
        expected = 2.0 * (1 - tanh_val**2)
        assert abs(a.grad - expected) < 1e-10


class TestSubtraction:
    def test_sub_two_scalars(self):
        a = Scalar(5.0)
        b = Scalar(2.0)
        c = a - b
        assert c.data == 3.0

    def test_sub_scalar_and_number(self):
        a = Scalar(5.0)
        c = a - 2.0
        assert c.data == 3.0

    def test_rsub_number_and_scalar(self):
        a = Scalar(2.0)
        c = 5.0 - a
        assert c.data == 3.0

    def test_sub_backward(self):
        a = Scalar(5.0)
        b = Scalar(2.0)
        c = a - b
        c.backward()

        assert a.grad == 1.0
        assert b.grad == -1.0


class TestDivision:
    def test_div_two_scalars(self):
        a = Scalar(6.0)
        b = Scalar(2.0)
        c = a / b
        assert c.data == 3.0

    def test_div_scalar_and_number(self):
        a = Scalar(6.0)
        c = a / 2.0
        assert c.data == 3.0

    def test_rdiv_number_and_scalar(self):
        a = Scalar(2.0)
        c = 6.0 / a
        assert c.data == 3.0

    def test_div_backward(self):
        a = Scalar(6.0)
        b = Scalar(2.0)
        c = a / b
        c.backward()

        # d/da(a/b) = 1/b = 0.5
        assert abs(a.grad - 0.5) < 1e-10
        # d/db(a/b) = -a/b^2 = -6/4 = -1.5
        assert abs(b.grad - (-1.5)) < 1e-10


class TestComplexGraphs:
    def test_complex_expression(self):
        a = Scalar(2.0)
        b = Scalar(3.0)
        c = a * b + a**2
        assert c.data == 10.0  # 2*3 + 2^2 = 6 + 4

    def test_complex_backward(self):
        a = Scalar(2.0)
        b = Scalar(3.0)
        c = a * b + a**2
        c.backward()

        # dc/da = b + 2*a = 3 + 4 = 7
        assert abs(a.grad - 7.0) < 1e-10
        # dc/db = a = 2
        assert abs(b.grad - 2.0) < 1e-10

    def test_neuron_like_computation(self):
        # Simple neuron: y = tanh(w*x + b)
        x = Scalar(0.5)
        w = Scalar(0.3)
        b = Scalar(0.2)

        y = (w * x + b).tanh()
        y.backward()

        assert y.grad == 1.0
        assert w.grad != 0.0
        assert b.grad != 0.0
        assert x.grad != 0.0

    def test_gradient_accumulation(self):
        # Test that gradients accumulate correctly in reused nodes
        a = Scalar(2.0)
        b = a + a  # a is used twice
        b.backward()

        # da/da (used twice) = 1 + 1 = 2
        assert a.grad == 2.0


class TestEdgeCases:
    def test_zero_multiplication(self):
        a = Scalar(5.0)
        b = Scalar(0.0)
        c = a * b
        assert c.data == 0.0

    def test_negative_numbers(self):
        a = Scalar(-3.0)
        b = Scalar(-2.0)
        c = a + b
        assert c.data == -5.0

    def test_power_of_zero(self):
        a = Scalar(2.0)
        b = a**0
        assert b.data == 1.0

    def test_large_numbers(self):
        a = Scalar(1e6)
        b = Scalar(1e6)
        c = a + b
        assert c.data == 2e6

    def test_small_numbers(self):
        a = Scalar(1e-6)
        b = Scalar(1e-6)
        c = a * b
        assert abs(c.data - 1e-12) < 1e-15


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

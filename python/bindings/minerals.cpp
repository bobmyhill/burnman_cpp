// ------------------------------------------------------
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: Copyright (C) 2025-2026 by the BurnMan Team.
//
// This file is part of BurnMan.
//
// Detailed license information governing the source code
// and contributions can be found in the LICENSE document.
//
// ------------------------------------------------------

#include "bindings.hpp"
#include "burnman/minerals/datasets.hpp"
#include "burnman/minerals/phase_aliases.hpp"

namespace burnman::python {
namespace {
py::dict covariance_dict(minerals::CovarianceData data) {
  py::dict result;
  result["endmember_names"] = std::move(data.endmember_names);
  result["covariance_matrix"] = std::move(data.covariance_matrix);
  return result;
}
} // namespace
void bind_minerals(py::module_ &m) {
  auto catalog = m.def_submodule(
      "minerals", "Native factories for complete published mineral datasets.");
  auto HP_2011_ds62 = catalog.def_submodule("HP_2011_ds62");
  HP_2011_ds62.def("fo", &minerals::HP_2011_ds62::fo);
  HP_2011_ds62.def("fa", &minerals::HP_2011_ds62::fa);
  HP_2011_ds62.def("teph", &minerals::HP_2011_ds62::teph);
  HP_2011_ds62.def("lrn", &minerals::HP_2011_ds62::lrn);
  HP_2011_ds62.def("mont", &minerals::HP_2011_ds62::mont);
  HP_2011_ds62.def("chum", &minerals::HP_2011_ds62::chum);
  HP_2011_ds62.def("chdr", &minerals::HP_2011_ds62::chdr);
  HP_2011_ds62.def("mwd", &minerals::HP_2011_ds62::mwd);
  HP_2011_ds62.def("fwd", &minerals::HP_2011_ds62::fwd);
  HP_2011_ds62.def("mrw", &minerals::HP_2011_ds62::mrw);
  HP_2011_ds62.def("frw", &minerals::HP_2011_ds62::frw);
  HP_2011_ds62.def("mpv", &minerals::HP_2011_ds62::mpv);
  HP_2011_ds62.def("fpv", &minerals::HP_2011_ds62::fpv);
  HP_2011_ds62.def("apv", &minerals::HP_2011_ds62::apv);
  HP_2011_ds62.def("cpv", &minerals::HP_2011_ds62::cpv);
  HP_2011_ds62.def("mak", &minerals::HP_2011_ds62::mak);
  HP_2011_ds62.def("fak", &minerals::HP_2011_ds62::fak);
  HP_2011_ds62.def("maj", &minerals::HP_2011_ds62::maj);
  HP_2011_ds62.def("py", &minerals::HP_2011_ds62::py);
  HP_2011_ds62.def("alm", &minerals::HP_2011_ds62::alm);
  HP_2011_ds62.def("spss", &minerals::HP_2011_ds62::spss);
  HP_2011_ds62.def("gr", &minerals::HP_2011_ds62::gr);
  HP_2011_ds62.def("andr", &minerals::HP_2011_ds62::andr);
  HP_2011_ds62.def("knor", &minerals::HP_2011_ds62::knor);
  HP_2011_ds62.def("osma", &minerals::HP_2011_ds62::osma);
  HP_2011_ds62.def("osmm", &minerals::HP_2011_ds62::osmm);
  HP_2011_ds62.def("osfa", &minerals::HP_2011_ds62::osfa);
  HP_2011_ds62.def("vsv", &minerals::HP_2011_ds62::vsv);
  HP_2011_ds62.def("andalusite", &minerals::HP_2011_ds62::andalusite);
  HP_2011_ds62.def("ky", &minerals::HP_2011_ds62::ky);
  HP_2011_ds62.def("sill", &minerals::HP_2011_ds62::sill);
  HP_2011_ds62.def("smul", &minerals::HP_2011_ds62::smul);
  HP_2011_ds62.def("amul", &minerals::HP_2011_ds62::amul);
  HP_2011_ds62.def("tpz", &minerals::HP_2011_ds62::tpz);
  HP_2011_ds62.def("mst", &minerals::HP_2011_ds62::mst);
  HP_2011_ds62.def("fst", &minerals::HP_2011_ds62::fst);
  HP_2011_ds62.def("mnst", &minerals::HP_2011_ds62::mnst);
  HP_2011_ds62.def("mctd", &minerals::HP_2011_ds62::mctd);
  HP_2011_ds62.def("fctd", &minerals::HP_2011_ds62::fctd);
  HP_2011_ds62.def("mnctd", &minerals::HP_2011_ds62::mnctd);
  HP_2011_ds62.def("merw", &minerals::HP_2011_ds62::merw);
  HP_2011_ds62.def("spu", &minerals::HP_2011_ds62::spu);
  HP_2011_ds62.def("zo", &minerals::HP_2011_ds62::zo);
  HP_2011_ds62.def("cz", &minerals::HP_2011_ds62::cz);
  HP_2011_ds62.def("ep", &minerals::HP_2011_ds62::ep);
  HP_2011_ds62.def("fep", &minerals::HP_2011_ds62::fep);
  HP_2011_ds62.def("pmt", &minerals::HP_2011_ds62::pmt);
  HP_2011_ds62.def("law", &minerals::HP_2011_ds62::law);
  HP_2011_ds62.def("mpm", &minerals::HP_2011_ds62::mpm);
  HP_2011_ds62.def("fpm", &minerals::HP_2011_ds62::fpm);
  HP_2011_ds62.def("jgd", &minerals::HP_2011_ds62::jgd);
  HP_2011_ds62.def("geh", &minerals::HP_2011_ds62::geh);
  HP_2011_ds62.def("ak", &minerals::HP_2011_ds62::ak);
  HP_2011_ds62.def("rnk", &minerals::HP_2011_ds62::rnk);
  HP_2011_ds62.def("ty", &minerals::HP_2011_ds62::ty);
  HP_2011_ds62.def("crd", &minerals::HP_2011_ds62::crd);
  HP_2011_ds62.def("hcrd", &minerals::HP_2011_ds62::hcrd);
  HP_2011_ds62.def("fcrd", &minerals::HP_2011_ds62::fcrd);
  HP_2011_ds62.def("mncrd", &minerals::HP_2011_ds62::mncrd);
  HP_2011_ds62.def("phA", &minerals::HP_2011_ds62::phA);
  HP_2011_ds62.def("sph", &minerals::HP_2011_ds62::sph);
  HP_2011_ds62.def("cstn", &minerals::HP_2011_ds62::cstn);
  HP_2011_ds62.def("zrc", &minerals::HP_2011_ds62::zrc);
  HP_2011_ds62.def("en", &minerals::HP_2011_ds62::en);
  HP_2011_ds62.def("pren", &minerals::HP_2011_ds62::pren);
  HP_2011_ds62.def("cen", &minerals::HP_2011_ds62::cen);
  HP_2011_ds62.def("hen", &minerals::HP_2011_ds62::hen);
  HP_2011_ds62.def("fs", &minerals::HP_2011_ds62::fs);
  HP_2011_ds62.def("mgts", &minerals::HP_2011_ds62::mgts);
  HP_2011_ds62.def("di", &minerals::HP_2011_ds62::di);
  HP_2011_ds62.def("hed", &minerals::HP_2011_ds62::hed);
  HP_2011_ds62.def("jd", &minerals::HP_2011_ds62::jd);
  HP_2011_ds62.def("acm", &minerals::HP_2011_ds62::acm);
  HP_2011_ds62.def("kos", &minerals::HP_2011_ds62::kos);
  HP_2011_ds62.def("cats", &minerals::HP_2011_ds62::cats);
  HP_2011_ds62.def("caes", &minerals::HP_2011_ds62::caes);
  HP_2011_ds62.def("rhod", &minerals::HP_2011_ds62::rhod);
  HP_2011_ds62.def("pxmn", &minerals::HP_2011_ds62::pxmn);
  HP_2011_ds62.def("wo", &minerals::HP_2011_ds62::wo);
  HP_2011_ds62.def("pswo", &minerals::HP_2011_ds62::pswo);
  HP_2011_ds62.def("wal", &minerals::HP_2011_ds62::wal);
  HP_2011_ds62.def("tr", &minerals::HP_2011_ds62::tr);
  HP_2011_ds62.def("fact", &minerals::HP_2011_ds62::fact);
  HP_2011_ds62.def("ts", &minerals::HP_2011_ds62::ts);
  HP_2011_ds62.def("parg", &minerals::HP_2011_ds62::parg);
  HP_2011_ds62.def("gl", &minerals::HP_2011_ds62::gl);
  HP_2011_ds62.def("fgl", &minerals::HP_2011_ds62::fgl);
  HP_2011_ds62.def("rieb", &minerals::HP_2011_ds62::rieb);
  HP_2011_ds62.def("anth", &minerals::HP_2011_ds62::anth);
  HP_2011_ds62.def("fanth", &minerals::HP_2011_ds62::fanth);
  HP_2011_ds62.def("cumm", &minerals::HP_2011_ds62::cumm);
  HP_2011_ds62.def("grun", &minerals::HP_2011_ds62::grun);
  HP_2011_ds62.def("ged", &minerals::HP_2011_ds62::ged);
  HP_2011_ds62.def("spr4", &minerals::HP_2011_ds62::spr4);
  HP_2011_ds62.def("spr5", &minerals::HP_2011_ds62::spr5);
  HP_2011_ds62.def("fspr", &minerals::HP_2011_ds62::fspr);
  HP_2011_ds62.def("mcar", &minerals::HP_2011_ds62::mcar);
  HP_2011_ds62.def("fcar", &minerals::HP_2011_ds62::fcar);
  HP_2011_ds62.def("deer", &minerals::HP_2011_ds62::deer);
  HP_2011_ds62.def("mu", &minerals::HP_2011_ds62::mu);
  HP_2011_ds62.def("cel", &minerals::HP_2011_ds62::cel);
  HP_2011_ds62.def("fcel", &minerals::HP_2011_ds62::fcel);
  HP_2011_ds62.def("pa", &minerals::HP_2011_ds62::pa);
  HP_2011_ds62.def("ma", &minerals::HP_2011_ds62::ma);
  HP_2011_ds62.def("phl", &minerals::HP_2011_ds62::phl);
  HP_2011_ds62.def("ann", &minerals::HP_2011_ds62::ann);
  HP_2011_ds62.def("mnbi", &minerals::HP_2011_ds62::mnbi);
  HP_2011_ds62.def("east", &minerals::HP_2011_ds62::east);
  HP_2011_ds62.def("naph", &minerals::HP_2011_ds62::naph);
  HP_2011_ds62.def("clin", &minerals::HP_2011_ds62::clin);
  HP_2011_ds62.def("ames", &minerals::HP_2011_ds62::ames);
  HP_2011_ds62.def("afchl", &minerals::HP_2011_ds62::afchl);
  HP_2011_ds62.def("daph", &minerals::HP_2011_ds62::daph);
  HP_2011_ds62.def("mnchl", &minerals::HP_2011_ds62::mnchl);
  HP_2011_ds62.def("sud", &minerals::HP_2011_ds62::sud);
  HP_2011_ds62.def("fsud", &minerals::HP_2011_ds62::fsud);
  HP_2011_ds62.def("prl", &minerals::HP_2011_ds62::prl);
  HP_2011_ds62.def("ta", &minerals::HP_2011_ds62::ta);
  HP_2011_ds62.def("fta", &minerals::HP_2011_ds62::fta);
  HP_2011_ds62.def("tats", &minerals::HP_2011_ds62::tats);
  HP_2011_ds62.def("tap", &minerals::HP_2011_ds62::tap);
  HP_2011_ds62.def("minn", &minerals::HP_2011_ds62::minn);
  HP_2011_ds62.def("minm", &minerals::HP_2011_ds62::minm);
  HP_2011_ds62.def("kao", &minerals::HP_2011_ds62::kao);
  HP_2011_ds62.def("pre", &minerals::HP_2011_ds62::pre);
  HP_2011_ds62.def("fpre", &minerals::HP_2011_ds62::fpre);
  HP_2011_ds62.def("chr", &minerals::HP_2011_ds62::chr);
  HP_2011_ds62.def("liz", &minerals::HP_2011_ds62::liz);
  HP_2011_ds62.def("glt", &minerals::HP_2011_ds62::glt);
  HP_2011_ds62.def("fstp", &minerals::HP_2011_ds62::fstp);
  HP_2011_ds62.def("mstp", &minerals::HP_2011_ds62::mstp);
  HP_2011_ds62.def("atg", &minerals::HP_2011_ds62::atg);
  HP_2011_ds62.def("ab", &minerals::HP_2011_ds62::ab);
  HP_2011_ds62.def("abh", &minerals::HP_2011_ds62::abh);
  HP_2011_ds62.def("mic", &minerals::HP_2011_ds62::mic);
  HP_2011_ds62.def("san", &minerals::HP_2011_ds62::san);
  HP_2011_ds62.def("an", &minerals::HP_2011_ds62::an);
  HP_2011_ds62.def("kcm", &minerals::HP_2011_ds62::kcm);
  HP_2011_ds62.def("wa", &minerals::HP_2011_ds62::wa);
  HP_2011_ds62.def("hol", &minerals::HP_2011_ds62::hol);
  HP_2011_ds62.def("q", &minerals::HP_2011_ds62::q);
  HP_2011_ds62.def("trd", &minerals::HP_2011_ds62::trd);
  HP_2011_ds62.def("crst", &minerals::HP_2011_ds62::crst);
  HP_2011_ds62.def("coe", &minerals::HP_2011_ds62::coe);
  HP_2011_ds62.def("stv", &minerals::HP_2011_ds62::stv);
  HP_2011_ds62.def("ne", &minerals::HP_2011_ds62::ne);
  HP_2011_ds62.def("cg", &minerals::HP_2011_ds62::cg);
  HP_2011_ds62.def("cgh", &minerals::HP_2011_ds62::cgh);
  HP_2011_ds62.def("sdl", &minerals::HP_2011_ds62::sdl);
  HP_2011_ds62.def("kls", &minerals::HP_2011_ds62::kls);
  HP_2011_ds62.def("lc", &minerals::HP_2011_ds62::lc);
  HP_2011_ds62.def("me", &minerals::HP_2011_ds62::me);
  HP_2011_ds62.def("wrk", &minerals::HP_2011_ds62::wrk);
  HP_2011_ds62.def("lmt", &minerals::HP_2011_ds62::lmt);
  HP_2011_ds62.def("heu", &minerals::HP_2011_ds62::heu);
  HP_2011_ds62.def("stlb", &minerals::HP_2011_ds62::stlb);
  HP_2011_ds62.def("anl", &minerals::HP_2011_ds62::anl);
  HP_2011_ds62.def("lime", &minerals::HP_2011_ds62::lime);
  HP_2011_ds62.def("ru", &minerals::HP_2011_ds62::ru);
  HP_2011_ds62.def("per", &minerals::HP_2011_ds62::per);
  HP_2011_ds62.def("fper", &minerals::HP_2011_ds62::fper);
  HP_2011_ds62.def("mang", &minerals::HP_2011_ds62::mang);
  HP_2011_ds62.def("cor", &minerals::HP_2011_ds62::cor);
  HP_2011_ds62.def("mcor", &minerals::HP_2011_ds62::mcor);
  HP_2011_ds62.def("hem", &minerals::HP_2011_ds62::hem);
  HP_2011_ds62.def("esk", &minerals::HP_2011_ds62::esk);
  HP_2011_ds62.def("bix", &minerals::HP_2011_ds62::bix);
  HP_2011_ds62.def("NiO", &minerals::HP_2011_ds62::NiO);
  HP_2011_ds62.def("pnt", &minerals::HP_2011_ds62::pnt);
  HP_2011_ds62.def("geik", &minerals::HP_2011_ds62::geik);
  HP_2011_ds62.def("ilm", &minerals::HP_2011_ds62::ilm);
  HP_2011_ds62.def("bdy", &minerals::HP_2011_ds62::bdy);
  HP_2011_ds62.def("ten", &minerals::HP_2011_ds62::ten);
  HP_2011_ds62.def("cup", &minerals::HP_2011_ds62::cup);
  HP_2011_ds62.def("sp", &minerals::HP_2011_ds62::sp);
  HP_2011_ds62.def("herc", &minerals::HP_2011_ds62::herc);
  HP_2011_ds62.def("mt", &minerals::HP_2011_ds62::mt);
  HP_2011_ds62.def("mft", &minerals::HP_2011_ds62::mft);
  HP_2011_ds62.def("usp", &minerals::HP_2011_ds62::usp);
  HP_2011_ds62.def("picr", &minerals::HP_2011_ds62::picr);
  HP_2011_ds62.def("br", &minerals::HP_2011_ds62::br);
  HP_2011_ds62.def("dsp", &minerals::HP_2011_ds62::dsp);
  HP_2011_ds62.def("gth", &minerals::HP_2011_ds62::gth);
  HP_2011_ds62.def("cc", &minerals::HP_2011_ds62::cc);
  HP_2011_ds62.def("arag", &minerals::HP_2011_ds62::arag);
  HP_2011_ds62.def("mag", &minerals::HP_2011_ds62::mag);
  HP_2011_ds62.def("sid", &minerals::HP_2011_ds62::sid);
  HP_2011_ds62.def("rhc", &minerals::HP_2011_ds62::rhc);
  HP_2011_ds62.def("dol", &minerals::HP_2011_ds62::dol);
  HP_2011_ds62.def("ank", &minerals::HP_2011_ds62::ank);
  HP_2011_ds62.def("syv", &minerals::HP_2011_ds62::syv);
  HP_2011_ds62.def("hlt", &minerals::HP_2011_ds62::hlt);
  HP_2011_ds62.def("pyr", &minerals::HP_2011_ds62::pyr);
  HP_2011_ds62.def("trot", &minerals::HP_2011_ds62::trot);
  HP_2011_ds62.def("tro", &minerals::HP_2011_ds62::tro);
  HP_2011_ds62.def("lot", &minerals::HP_2011_ds62::lot);
  HP_2011_ds62.def("trov", &minerals::HP_2011_ds62::trov);
  HP_2011_ds62.def("any", &minerals::HP_2011_ds62::any);
  HP_2011_ds62.def("iron", &minerals::HP_2011_ds62::iron);
  HP_2011_ds62.def("Ni", &minerals::HP_2011_ds62::Ni);
  HP_2011_ds62.def("Cu", &minerals::HP_2011_ds62::Cu);
  HP_2011_ds62.def("gph", &minerals::HP_2011_ds62::gph);
  HP_2011_ds62.def("diam", &minerals::HP_2011_ds62::diam);
  HP_2011_ds62.def("S", &minerals::HP_2011_ds62::S);
  HP_2011_ds62.def("syvL", &minerals::HP_2011_ds62::syvL);
  HP_2011_ds62.def("hltL", &minerals::HP_2011_ds62::hltL);
  HP_2011_ds62.def("perL", &minerals::HP_2011_ds62::perL);
  HP_2011_ds62.def("limL", &minerals::HP_2011_ds62::limL);
  HP_2011_ds62.def("corL", &minerals::HP_2011_ds62::corL);
  HP_2011_ds62.def("qL", &minerals::HP_2011_ds62::qL);
  HP_2011_ds62.def("h2oL", &minerals::HP_2011_ds62::h2oL);
  HP_2011_ds62.def("foL", &minerals::HP_2011_ds62::foL);
  HP_2011_ds62.def("faL", &minerals::HP_2011_ds62::faL);
  HP_2011_ds62.def("woL", &minerals::HP_2011_ds62::woL);
  HP_2011_ds62.def("enL", &minerals::HP_2011_ds62::enL);
  HP_2011_ds62.def("diL", &minerals::HP_2011_ds62::diL);
  HP_2011_ds62.def("silL", &minerals::HP_2011_ds62::silL);
  HP_2011_ds62.def("anL", &minerals::HP_2011_ds62::anL);
  HP_2011_ds62.def("kspL", &minerals::HP_2011_ds62::kspL);
  HP_2011_ds62.def("abL", &minerals::HP_2011_ds62::abL);
  HP_2011_ds62.def("neL", &minerals::HP_2011_ds62::neL);
  HP_2011_ds62.def("lcL", &minerals::HP_2011_ds62::lcL);
  HP_2011_ds62.def(
      "cov", []() { return covariance_dict(minerals::HP_2011_ds62::cov()); },
      "Return endmember zero-point energy covariances in (J/mol)². The "
      "endmember_names list gives the row and column ordering. Each call "
      "returns independent data.");
  auto HGP_2018_ds633 = catalog.def_submodule("HGP_2018_ds633");
  HGP_2018_ds633.def("fo", &minerals::HGP_2018_ds633::fo);
  HGP_2018_ds633.def("fa", &minerals::HGP_2018_ds633::fa);
  HGP_2018_ds633.def("teph", &minerals::HGP_2018_ds633::teph);
  HGP_2018_ds633.def("lrn", &minerals::HGP_2018_ds633::lrn);
  HGP_2018_ds633.def("mont", &minerals::HGP_2018_ds633::mont);
  HGP_2018_ds633.def("chum", &minerals::HGP_2018_ds633::chum);
  HGP_2018_ds633.def("chdr", &minerals::HGP_2018_ds633::chdr);
  HGP_2018_ds633.def("mwd", &minerals::HGP_2018_ds633::mwd);
  HGP_2018_ds633.def("fwd", &minerals::HGP_2018_ds633::fwd);
  HGP_2018_ds633.def("mrw", &minerals::HGP_2018_ds633::mrw);
  HGP_2018_ds633.def("frw", &minerals::HGP_2018_ds633::frw);
  HGP_2018_ds633.def("mpv", &minerals::HGP_2018_ds633::mpv);
  HGP_2018_ds633.def("fpv", &minerals::HGP_2018_ds633::fpv);
  HGP_2018_ds633.def("apv", &minerals::HGP_2018_ds633::apv);
  HGP_2018_ds633.def("npv", &minerals::HGP_2018_ds633::npv);
  HGP_2018_ds633.def("ppv", &minerals::HGP_2018_ds633::ppv);
  HGP_2018_ds633.def("cpv", &minerals::HGP_2018_ds633::cpv);
  HGP_2018_ds633.def("mak", &minerals::HGP_2018_ds633::mak);
  HGP_2018_ds633.def("fak", &minerals::HGP_2018_ds633::fak);
  HGP_2018_ds633.def("maj", &minerals::HGP_2018_ds633::maj);
  HGP_2018_ds633.def("nagt", &minerals::HGP_2018_ds633::nagt);
  HGP_2018_ds633.def("py", &minerals::HGP_2018_ds633::py);
  HGP_2018_ds633.def("alm", &minerals::HGP_2018_ds633::alm);
  HGP_2018_ds633.def("spss", &minerals::HGP_2018_ds633::spss);
  HGP_2018_ds633.def("gr", &minerals::HGP_2018_ds633::gr);
  HGP_2018_ds633.def("andr", &minerals::HGP_2018_ds633::andr);
  HGP_2018_ds633.def("ski", &minerals::HGP_2018_ds633::ski);
  HGP_2018_ds633.def("knor", &minerals::HGP_2018_ds633::knor);
  HGP_2018_ds633.def("uv", &minerals::HGP_2018_ds633::uv);
  HGP_2018_ds633.def("osma", &minerals::HGP_2018_ds633::osma);
  HGP_2018_ds633.def("osmm", &minerals::HGP_2018_ds633::osmm);
  HGP_2018_ds633.def("osfa", &minerals::HGP_2018_ds633::osfa);
  HGP_2018_ds633.def("vsv", &minerals::HGP_2018_ds633::vsv);
  HGP_2018_ds633.def("andalusite", &minerals::HGP_2018_ds633::andalusite);
  HGP_2018_ds633.def("ky", &minerals::HGP_2018_ds633::ky);
  HGP_2018_ds633.def("sill", &minerals::HGP_2018_ds633::sill);
  HGP_2018_ds633.def("smul", &minerals::HGP_2018_ds633::smul);
  HGP_2018_ds633.def("amul", &minerals::HGP_2018_ds633::amul);
  HGP_2018_ds633.def("tpz", &minerals::HGP_2018_ds633::tpz);
  HGP_2018_ds633.def("mst", &minerals::HGP_2018_ds633::mst);
  HGP_2018_ds633.def("fst", &minerals::HGP_2018_ds633::fst);
  HGP_2018_ds633.def("mnst", &minerals::HGP_2018_ds633::mnst);
  HGP_2018_ds633.def("mctd", &minerals::HGP_2018_ds633::mctd);
  HGP_2018_ds633.def("fctd", &minerals::HGP_2018_ds633::fctd);
  HGP_2018_ds633.def("mnctd", &minerals::HGP_2018_ds633::mnctd);
  HGP_2018_ds633.def("merw", &minerals::HGP_2018_ds633::merw);
  HGP_2018_ds633.def("spu", &minerals::HGP_2018_ds633::spu);
  HGP_2018_ds633.def("zo", &minerals::HGP_2018_ds633::zo);
  HGP_2018_ds633.def("cz", &minerals::HGP_2018_ds633::cz);
  HGP_2018_ds633.def("ep", &minerals::HGP_2018_ds633::ep);
  HGP_2018_ds633.def("fep", &minerals::HGP_2018_ds633::fep);
  HGP_2018_ds633.def("pmt", &minerals::HGP_2018_ds633::pmt);
  HGP_2018_ds633.def("law", &minerals::HGP_2018_ds633::law);
  HGP_2018_ds633.def("mpm", &minerals::HGP_2018_ds633::mpm);
  HGP_2018_ds633.def("fpm", &minerals::HGP_2018_ds633::fpm);
  HGP_2018_ds633.def("jgd", &minerals::HGP_2018_ds633::jgd);
  HGP_2018_ds633.def("geh", &minerals::HGP_2018_ds633::geh);
  HGP_2018_ds633.def("ak", &minerals::HGP_2018_ds633::ak);
  HGP_2018_ds633.def("rnk", &minerals::HGP_2018_ds633::rnk);
  HGP_2018_ds633.def("ty", &minerals::HGP_2018_ds633::ty);
  HGP_2018_ds633.def("crd", &minerals::HGP_2018_ds633::crd);
  HGP_2018_ds633.def("hcrd", &minerals::HGP_2018_ds633::hcrd);
  HGP_2018_ds633.def("fcrd", &minerals::HGP_2018_ds633::fcrd);
  HGP_2018_ds633.def("mncrd", &minerals::HGP_2018_ds633::mncrd);
  HGP_2018_ds633.def("phA", &minerals::HGP_2018_ds633::phA);
  HGP_2018_ds633.def("phD", &minerals::HGP_2018_ds633::phD);
  HGP_2018_ds633.def("phE", &minerals::HGP_2018_ds633::phE);
  HGP_2018_ds633.def("shB", &minerals::HGP_2018_ds633::shB);
  HGP_2018_ds633.def("sph", &minerals::HGP_2018_ds633::sph);
  HGP_2018_ds633.def("cstn", &minerals::HGP_2018_ds633::cstn);
  HGP_2018_ds633.def("zrc", &minerals::HGP_2018_ds633::zrc);
  HGP_2018_ds633.def("zrt", &minerals::HGP_2018_ds633::zrt);
  HGP_2018_ds633.def("tcn", &minerals::HGP_2018_ds633::tcn);
  HGP_2018_ds633.def("en", &minerals::HGP_2018_ds633::en);
  HGP_2018_ds633.def("pren", &minerals::HGP_2018_ds633::pren);
  HGP_2018_ds633.def("cen", &minerals::HGP_2018_ds633::cen);
  HGP_2018_ds633.def("hen", &minerals::HGP_2018_ds633::hen);
  HGP_2018_ds633.def("hfs", &minerals::HGP_2018_ds633::hfs);
  HGP_2018_ds633.def("fs", &minerals::HGP_2018_ds633::fs);
  HGP_2018_ds633.def("mgts", &minerals::HGP_2018_ds633::mgts);
  HGP_2018_ds633.def("di", &minerals::HGP_2018_ds633::di);
  HGP_2018_ds633.def("hed", &minerals::HGP_2018_ds633::hed);
  HGP_2018_ds633.def("jd", &minerals::HGP_2018_ds633::jd);
  HGP_2018_ds633.def("kjd", &minerals::HGP_2018_ds633::kjd);
  HGP_2018_ds633.def("acm", &minerals::HGP_2018_ds633::acm);
  HGP_2018_ds633.def("kos", &minerals::HGP_2018_ds633::kos);
  HGP_2018_ds633.def("cats", &minerals::HGP_2018_ds633::cats);
  HGP_2018_ds633.def("caes", &minerals::HGP_2018_ds633::caes);
  HGP_2018_ds633.def("rhod", &minerals::HGP_2018_ds633::rhod);
  HGP_2018_ds633.def("pxmn", &minerals::HGP_2018_ds633::pxmn);
  HGP_2018_ds633.def("wo", &minerals::HGP_2018_ds633::wo);
  HGP_2018_ds633.def("pswo", &minerals::HGP_2018_ds633::pswo);
  HGP_2018_ds633.def("wal", &minerals::HGP_2018_ds633::wal);
  HGP_2018_ds633.def("tr", &minerals::HGP_2018_ds633::tr);
  HGP_2018_ds633.def("fact", &minerals::HGP_2018_ds633::fact);
  HGP_2018_ds633.def("ts", &minerals::HGP_2018_ds633::ts);
  HGP_2018_ds633.def("parg", &minerals::HGP_2018_ds633::parg);
  HGP_2018_ds633.def("gl", &minerals::HGP_2018_ds633::gl);
  HGP_2018_ds633.def("fgl", &minerals::HGP_2018_ds633::fgl);
  HGP_2018_ds633.def("nyb", &minerals::HGP_2018_ds633::nyb);
  HGP_2018_ds633.def("rieb", &minerals::HGP_2018_ds633::rieb);
  HGP_2018_ds633.def("anth", &minerals::HGP_2018_ds633::anth);
  HGP_2018_ds633.def("fanth", &minerals::HGP_2018_ds633::fanth);
  HGP_2018_ds633.def("cumm", &minerals::HGP_2018_ds633::cumm);
  HGP_2018_ds633.def("grun", &minerals::HGP_2018_ds633::grun);
  HGP_2018_ds633.def("ged", &minerals::HGP_2018_ds633::ged);
  HGP_2018_ds633.def("spr4", &minerals::HGP_2018_ds633::spr4);
  HGP_2018_ds633.def("spr5", &minerals::HGP_2018_ds633::spr5);
  HGP_2018_ds633.def("fspr", &minerals::HGP_2018_ds633::fspr);
  HGP_2018_ds633.def("mcar", &minerals::HGP_2018_ds633::mcar);
  HGP_2018_ds633.def("fcar", &minerals::HGP_2018_ds633::fcar);
  HGP_2018_ds633.def("deer", &minerals::HGP_2018_ds633::deer);
  HGP_2018_ds633.def("mu", &minerals::HGP_2018_ds633::mu);
  HGP_2018_ds633.def("cel", &minerals::HGP_2018_ds633::cel);
  HGP_2018_ds633.def("fcel", &minerals::HGP_2018_ds633::fcel);
  HGP_2018_ds633.def("pa", &minerals::HGP_2018_ds633::pa);
  HGP_2018_ds633.def("ma", &minerals::HGP_2018_ds633::ma);
  HGP_2018_ds633.def("phl", &minerals::HGP_2018_ds633::phl);
  HGP_2018_ds633.def("ann", &minerals::HGP_2018_ds633::ann);
  HGP_2018_ds633.def("mnbi", &minerals::HGP_2018_ds633::mnbi);
  HGP_2018_ds633.def("east", &minerals::HGP_2018_ds633::east);
  HGP_2018_ds633.def("naph", &minerals::HGP_2018_ds633::naph);
  HGP_2018_ds633.def("tan", &minerals::HGP_2018_ds633::tan);
  HGP_2018_ds633.def("clin", &minerals::HGP_2018_ds633::clin);
  HGP_2018_ds633.def("ames", &minerals::HGP_2018_ds633::ames);
  HGP_2018_ds633.def("afchl", &minerals::HGP_2018_ds633::afchl);
  HGP_2018_ds633.def("daph", &minerals::HGP_2018_ds633::daph);
  HGP_2018_ds633.def("mnchl", &minerals::HGP_2018_ds633::mnchl);
  HGP_2018_ds633.def("sud", &minerals::HGP_2018_ds633::sud);
  HGP_2018_ds633.def("fsud", &minerals::HGP_2018_ds633::fsud);
  HGP_2018_ds633.def("prl", &minerals::HGP_2018_ds633::prl);
  HGP_2018_ds633.def("ta", &minerals::HGP_2018_ds633::ta);
  HGP_2018_ds633.def("fta", &minerals::HGP_2018_ds633::fta);
  HGP_2018_ds633.def("tats", &minerals::HGP_2018_ds633::tats);
  HGP_2018_ds633.def("tap", &minerals::HGP_2018_ds633::tap);
  HGP_2018_ds633.def("nta", &minerals::HGP_2018_ds633::nta);
  HGP_2018_ds633.def("minn", &minerals::HGP_2018_ds633::minn);
  HGP_2018_ds633.def("minm", &minerals::HGP_2018_ds633::minm);
  HGP_2018_ds633.def("kao", &minerals::HGP_2018_ds633::kao);
  HGP_2018_ds633.def("pre", &minerals::HGP_2018_ds633::pre);
  HGP_2018_ds633.def("fpre", &minerals::HGP_2018_ds633::fpre);
  HGP_2018_ds633.def("chr", &minerals::HGP_2018_ds633::chr);
  HGP_2018_ds633.def("liz", &minerals::HGP_2018_ds633::liz);
  HGP_2018_ds633.def("glt", &minerals::HGP_2018_ds633::glt);
  HGP_2018_ds633.def("fstp", &minerals::HGP_2018_ds633::fstp);
  HGP_2018_ds633.def("mstp", &minerals::HGP_2018_ds633::mstp);
  HGP_2018_ds633.def("atg", &minerals::HGP_2018_ds633::atg);
  HGP_2018_ds633.def("ab", &minerals::HGP_2018_ds633::ab);
  HGP_2018_ds633.def("abh", &minerals::HGP_2018_ds633::abh);
  HGP_2018_ds633.def("mic", &minerals::HGP_2018_ds633::mic);
  HGP_2018_ds633.def("san", &minerals::HGP_2018_ds633::san);
  HGP_2018_ds633.def("an", &minerals::HGP_2018_ds633::an);
  HGP_2018_ds633.def("kcm", &minerals::HGP_2018_ds633::kcm);
  HGP_2018_ds633.def("wa", &minerals::HGP_2018_ds633::wa);
  HGP_2018_ds633.def("hol", &minerals::HGP_2018_ds633::hol);
  HGP_2018_ds633.def("q", &minerals::HGP_2018_ds633::q);
  HGP_2018_ds633.def("trd", &minerals::HGP_2018_ds633::trd);
  HGP_2018_ds633.def("crst", &minerals::HGP_2018_ds633::crst);
  HGP_2018_ds633.def("coe", &minerals::HGP_2018_ds633::coe);
  HGP_2018_ds633.def("stv", &minerals::HGP_2018_ds633::stv);
  HGP_2018_ds633.def("ne", &minerals::HGP_2018_ds633::ne);
  HGP_2018_ds633.def("cg", &minerals::HGP_2018_ds633::cg);
  HGP_2018_ds633.def("cgh", &minerals::HGP_2018_ds633::cgh);
  HGP_2018_ds633.def("macf", &minerals::HGP_2018_ds633::macf);
  HGP_2018_ds633.def("mscf", &minerals::HGP_2018_ds633::mscf);
  HGP_2018_ds633.def("fscf", &minerals::HGP_2018_ds633::fscf);
  HGP_2018_ds633.def("nacf", &minerals::HGP_2018_ds633::nacf);
  HGP_2018_ds633.def("cacf", &minerals::HGP_2018_ds633::cacf);
  HGP_2018_ds633.def("manal", &minerals::HGP_2018_ds633::manal);
  HGP_2018_ds633.def("nanal", &minerals::HGP_2018_ds633::nanal);
  HGP_2018_ds633.def("msnal", &minerals::HGP_2018_ds633::msnal);
  HGP_2018_ds633.def("fsnal", &minerals::HGP_2018_ds633::fsnal);
  HGP_2018_ds633.def("canal", &minerals::HGP_2018_ds633::canal);
  HGP_2018_ds633.def("sdl", &minerals::HGP_2018_ds633::sdl);
  HGP_2018_ds633.def("kls", &minerals::HGP_2018_ds633::kls);
  HGP_2018_ds633.def("lc", &minerals::HGP_2018_ds633::lc);
  HGP_2018_ds633.def("me", &minerals::HGP_2018_ds633::me);
  HGP_2018_ds633.def("wrk", &minerals::HGP_2018_ds633::wrk);
  HGP_2018_ds633.def("lmt", &minerals::HGP_2018_ds633::lmt);
  HGP_2018_ds633.def("heu", &minerals::HGP_2018_ds633::heu);
  HGP_2018_ds633.def("stlb", &minerals::HGP_2018_ds633::stlb);
  HGP_2018_ds633.def("anl", &minerals::HGP_2018_ds633::anl);
  HGP_2018_ds633.def("lime", &minerals::HGP_2018_ds633::lime);
  HGP_2018_ds633.def("ru", &minerals::HGP_2018_ds633::ru);
  HGP_2018_ds633.def("per", &minerals::HGP_2018_ds633::per);
  HGP_2018_ds633.def("fper", &minerals::HGP_2018_ds633::fper);
  HGP_2018_ds633.def("wu", &minerals::HGP_2018_ds633::wu);
  HGP_2018_ds633.def("mang", &minerals::HGP_2018_ds633::mang);
  HGP_2018_ds633.def("cor", &minerals::HGP_2018_ds633::cor);
  HGP_2018_ds633.def("mcor", &minerals::HGP_2018_ds633::mcor);
  HGP_2018_ds633.def("hem", &minerals::HGP_2018_ds633::hem);
  HGP_2018_ds633.def("esk", &minerals::HGP_2018_ds633::esk);
  HGP_2018_ds633.def("bix", &minerals::HGP_2018_ds633::bix);
  HGP_2018_ds633.def("NiO", &minerals::HGP_2018_ds633::NiO);
  HGP_2018_ds633.def("pnt", &minerals::HGP_2018_ds633::pnt);
  HGP_2018_ds633.def("geik", &minerals::HGP_2018_ds633::geik);
  HGP_2018_ds633.def("ilm", &minerals::HGP_2018_ds633::ilm);
  HGP_2018_ds633.def("bdy", &minerals::HGP_2018_ds633::bdy);
  HGP_2018_ds633.def("bdyT", &minerals::HGP_2018_ds633::bdyT);
  HGP_2018_ds633.def("bdyC", &minerals::HGP_2018_ds633::bdyC);
  HGP_2018_ds633.def("ten", &minerals::HGP_2018_ds633::ten);
  HGP_2018_ds633.def("cup", &minerals::HGP_2018_ds633::cup);
  HGP_2018_ds633.def("sp", &minerals::HGP_2018_ds633::sp);
  HGP_2018_ds633.def("herc", &minerals::HGP_2018_ds633::herc);
  HGP_2018_ds633.def("mt", &minerals::HGP_2018_ds633::mt);
  HGP_2018_ds633.def("mft", &minerals::HGP_2018_ds633::mft);
  HGP_2018_ds633.def("qnd", &minerals::HGP_2018_ds633::qnd);
  HGP_2018_ds633.def("usp", &minerals::HGP_2018_ds633::usp);
  HGP_2018_ds633.def("picr", &minerals::HGP_2018_ds633::picr);
  HGP_2018_ds633.def("br", &minerals::HGP_2018_ds633::br);
  HGP_2018_ds633.def("dsp", &minerals::HGP_2018_ds633::dsp);
  HGP_2018_ds633.def("gth", &minerals::HGP_2018_ds633::gth);
  HGP_2018_ds633.def("cc", &minerals::HGP_2018_ds633::cc);
  HGP_2018_ds633.def("arag", &minerals::HGP_2018_ds633::arag);
  HGP_2018_ds633.def("mag", &minerals::HGP_2018_ds633::mag);
  HGP_2018_ds633.def("sid", &minerals::HGP_2018_ds633::sid);
  HGP_2018_ds633.def("rhc", &minerals::HGP_2018_ds633::rhc);
  HGP_2018_ds633.def("dol", &minerals::HGP_2018_ds633::dol);
  HGP_2018_ds633.def("ank", &minerals::HGP_2018_ds633::ank);
  HGP_2018_ds633.def("syv", &minerals::HGP_2018_ds633::syv);
  HGP_2018_ds633.def("hlt", &minerals::HGP_2018_ds633::hlt);
  HGP_2018_ds633.def("pyr", &minerals::HGP_2018_ds633::pyr);
  HGP_2018_ds633.def("trot", &minerals::HGP_2018_ds633::trot);
  HGP_2018_ds633.def("tro", &minerals::HGP_2018_ds633::tro);
  HGP_2018_ds633.def("lot", &minerals::HGP_2018_ds633::lot);
  HGP_2018_ds633.def("trov", &minerals::HGP_2018_ds633::trov);
  HGP_2018_ds633.def("any", &minerals::HGP_2018_ds633::any);
  HGP_2018_ds633.def("iron", &minerals::HGP_2018_ds633::iron);
  HGP_2018_ds633.def("Ni", &minerals::HGP_2018_ds633::Ni);
  HGP_2018_ds633.def("Cu", &minerals::HGP_2018_ds633::Cu);
  HGP_2018_ds633.def("gph", &minerals::HGP_2018_ds633::gph);
  HGP_2018_ds633.def("diam", &minerals::HGP_2018_ds633::diam);
  HGP_2018_ds633.def("S", &minerals::HGP_2018_ds633::S);
  HGP_2018_ds633.def("syvL", &minerals::HGP_2018_ds633::syvL);
  HGP_2018_ds633.def("hltL", &minerals::HGP_2018_ds633::hltL);
  HGP_2018_ds633.def("perL", &minerals::HGP_2018_ds633::perL);
  HGP_2018_ds633.def("limL", &minerals::HGP_2018_ds633::limL);
  HGP_2018_ds633.def("corL", &minerals::HGP_2018_ds633::corL);
  HGP_2018_ds633.def("eskL", &minerals::HGP_2018_ds633::eskL);
  HGP_2018_ds633.def("hemL", &minerals::HGP_2018_ds633::hemL);
  HGP_2018_ds633.def("qL", &minerals::HGP_2018_ds633::qL);
  HGP_2018_ds633.def("h2oL", &minerals::HGP_2018_ds633::h2oL);
  HGP_2018_ds633.def("foL", &minerals::HGP_2018_ds633::foL);
  HGP_2018_ds633.def("faL", &minerals::HGP_2018_ds633::faL);
  HGP_2018_ds633.def("woL", &minerals::HGP_2018_ds633::woL);
  HGP_2018_ds633.def("enL", &minerals::HGP_2018_ds633::enL);
  HGP_2018_ds633.def("diL", &minerals::HGP_2018_ds633::diL);
  HGP_2018_ds633.def("silL", &minerals::HGP_2018_ds633::silL);
  HGP_2018_ds633.def("anL", &minerals::HGP_2018_ds633::anL);
  HGP_2018_ds633.def("kspL", &minerals::HGP_2018_ds633::kspL);
  HGP_2018_ds633.def("abL", &minerals::HGP_2018_ds633::abL);
  HGP_2018_ds633.def("neL", &minerals::HGP_2018_ds633::neL);
  HGP_2018_ds633.def("lcL", &minerals::HGP_2018_ds633::lcL);
  HGP_2018_ds633.def("ruL", &minerals::HGP_2018_ds633::ruL);
  HGP_2018_ds633.def("bdyL", &minerals::HGP_2018_ds633::bdyL);
  HGP_2018_ds633.def("q4L", &minerals::HGP_2018_ds633::q4L);
  HGP_2018_ds633.def("sl1L", &minerals::HGP_2018_ds633::sl1L);
  HGP_2018_ds633.def("wo1L", &minerals::HGP_2018_ds633::wo1L);
  HGP_2018_ds633.def("fo2L", &minerals::HGP_2018_ds633::fo2L);
  HGP_2018_ds633.def("fa2L", &minerals::HGP_2018_ds633::fa2L);
  HGP_2018_ds633.def("jdL", &minerals::HGP_2018_ds633::jdL);
  HGP_2018_ds633.def("hmL", &minerals::HGP_2018_ds633::hmL);
  HGP_2018_ds633.def("ekL", &minerals::HGP_2018_ds633::ekL);
  HGP_2018_ds633.def("tiL", &minerals::HGP_2018_ds633::tiL);
  HGP_2018_ds633.def("kjL", &minerals::HGP_2018_ds633::kjL);
  HGP_2018_ds633.def("ctL", &minerals::HGP_2018_ds633::ctL);
  HGP_2018_ds633.def("h2o1L", &minerals::HGP_2018_ds633::h2o1L);
  HGP_2018_ds633.def("silicate_melt", &minerals::HGP_2018_ds633::silicate_melt);
  HGP_2018_ds633.def("CMS_melt", &minerals::HGP_2018_ds633::CMS_melt);
  HGP_2018_ds633.def("MS_melt", &minerals::HGP_2018_ds633::MS_melt);
  HGP_2018_ds633.def(
      "cov", []() { return covariance_dict(minerals::HGP_2018_ds633::cov()); },
      "Return endmember zero-point energy covariances in (J/mol)². The "
      "endmember_names list gives the row and column ordering. Each call "
      "returns independent data.");
  auto mb50NCKFMASHTO = catalog.def_submodule("mb50NCKFMASHTO");
  mb50NCKFMASHTO.def("cats_nood", &minerals::mb50NCKFMASHTO::cats_nood);
  mb50NCKFMASHTO.def("hem_nood", &minerals::mb50NCKFMASHTO::hem_nood);
  mb50NCKFMASHTO.def("ilm_nood", &minerals::mb50NCKFMASHTO::ilm_nood);
  mb50NCKFMASHTO.def("q4L", &minerals::mb50NCKFMASHTO::q4L);
  mb50NCKFMASHTO.def("wo1L", &minerals::mb50NCKFMASHTO::wo1L);
  mb50NCKFMASHTO.def("sl1L", &minerals::mb50NCKFMASHTO::sl1L);
  mb50NCKFMASHTO.def("fa2L", &minerals::mb50NCKFMASHTO::fa2L);
  mb50NCKFMASHTO.def("fo2L", &minerals::mb50NCKFMASHTO::fo2L);
  mb50NCKFMASHTO.def("anoL", &minerals::mb50NCKFMASHTO::anoL);
  mb50NCKFMASHTO.def("tsm", &minerals::mb50NCKFMASHTO::tsm);
  mb50NCKFMASHTO.def("prgm", &minerals::mb50NCKFMASHTO::prgm);
  mb50NCKFMASHTO.def("glm", &minerals::mb50NCKFMASHTO::glm);
  mb50NCKFMASHTO.def("grnm", &minerals::mb50NCKFMASHTO::grnm);
  mb50NCKFMASHTO.def("a", &minerals::mb50NCKFMASHTO::a);
  mb50NCKFMASHTO.def("b", &minerals::mb50NCKFMASHTO::b);
  mb50NCKFMASHTO.def("mrb", &minerals::mb50NCKFMASHTO::mrb);
  mb50NCKFMASHTO.def("kprg", &minerals::mb50NCKFMASHTO::kprg);
  mb50NCKFMASHTO.def("tts", &minerals::mb50NCKFMASHTO::tts);
  mb50NCKFMASHTO.def("cenh", &minerals::mb50NCKFMASHTO::cenh);
  mb50NCKFMASHTO.def("cfs", &minerals::mb50NCKFMASHTO::cfs);
  mb50NCKFMASHTO.def("jdm", &minerals::mb50NCKFMASHTO::jdm);
  mb50NCKFMASHTO.def("acmm", &minerals::mb50NCKFMASHTO::acmm);
  mb50NCKFMASHTO.def("ocats", &minerals::mb50NCKFMASHTO::ocats);
  mb50NCKFMASHTO.def("dcats", &minerals::mb50NCKFMASHTO::dcats);
  mb50NCKFMASHTO.def("fmc", &minerals::mb50NCKFMASHTO::fmc);
  mb50NCKFMASHTO.def("acmm_dio", &minerals::mb50NCKFMASHTO::acmm_dio);
  mb50NCKFMASHTO.def("om", &minerals::mb50NCKFMASHTO::om);
  mb50NCKFMASHTO.def("cfm", &minerals::mb50NCKFMASHTO::cfm);
  mb50NCKFMASHTO.def("jac", &minerals::mb50NCKFMASHTO::jac);
  mb50NCKFMASHTO.def("fm", &minerals::mb50NCKFMASHTO::fm);
  mb50NCKFMASHTO.def("fopx", &minerals::mb50NCKFMASHTO::fopx);
  mb50NCKFMASHTO.def("odi", &minerals::mb50NCKFMASHTO::odi);
  mb50NCKFMASHTO.def("kho", &minerals::mb50NCKFMASHTO::kho);
  mb50NCKFMASHTO.def("abm", &minerals::mb50NCKFMASHTO::abm);
  mb50NCKFMASHTO.def("anm", &minerals::mb50NCKFMASHTO::anm);
  mb50NCKFMASHTO.def("anC", &minerals::mb50NCKFMASHTO::anC);
  mb50NCKFMASHTO.def("abhI", &minerals::mb50NCKFMASHTO::abhI);
  mb50NCKFMASHTO.def("oilm", &minerals::mb50NCKFMASHTO::oilm);
  mb50NCKFMASHTO.def("dilm", &minerals::mb50NCKFMASHTO::dilm);
  mb50NCKFMASHTO.def("dhem", &minerals::mb50NCKFMASHTO::dhem);
  mb50NCKFMASHTO.def("annm", &minerals::mb50NCKFMASHTO::annm);
  mb50NCKFMASHTO.def("obi", &minerals::mb50NCKFMASHTO::obi);
  mb50NCKFMASHTO.def("tbi", &minerals::mb50NCKFMASHTO::tbi);
  mb50NCKFMASHTO.def("fbi", &minerals::mb50NCKFMASHTO::fbi);
  mb50NCKFMASHTO.def("mam", &minerals::mb50NCKFMASHTO::mam);
  mb50NCKFMASHTO.def("fmu", &minerals::mb50NCKFMASHTO::fmu);
  mb50NCKFMASHTO.def("ochl1", &minerals::mb50NCKFMASHTO::ochl1);
  mb50NCKFMASHTO.def("ochl4", &minerals::mb50NCKFMASHTO::ochl4);
  mb50NCKFMASHTO.def("f3clin", &minerals::mb50NCKFMASHTO::f3clin);
  mb50NCKFMASHTO.def("L", &minerals::mb50NCKFMASHTO::L);
  mb50NCKFMASHTO.def("hb", &minerals::mb50NCKFMASHTO::hb);
  mb50NCKFMASHTO.def("aug", &minerals::mb50NCKFMASHTO::aug);
  mb50NCKFMASHTO.def("dio", &minerals::mb50NCKFMASHTO::dio);
  mb50NCKFMASHTO.def("opx", &minerals::mb50NCKFMASHTO::opx);
  mb50NCKFMASHTO.def("g", &minerals::mb50NCKFMASHTO::g);
  mb50NCKFMASHTO.def("ol", &minerals::mb50NCKFMASHTO::ol);
  mb50NCKFMASHTO.def("pl4tr", &minerals::mb50NCKFMASHTO::pl4tr);
  mb50NCKFMASHTO.def("abc", &minerals::mb50NCKFMASHTO::abc);
  mb50NCKFMASHTO.def("k4tr", &minerals::mb50NCKFMASHTO::k4tr);
  mb50NCKFMASHTO.def("ksp", &minerals::mb50NCKFMASHTO::ksp);
  mb50NCKFMASHTO.def("plc", &minerals::mb50NCKFMASHTO::plc);
  mb50NCKFMASHTO.def("pli", &minerals::mb50NCKFMASHTO::pli);
  mb50NCKFMASHTO.def("sp", &minerals::mb50NCKFMASHTO::sp);
  mb50NCKFMASHTO.def("ilm", &minerals::mb50NCKFMASHTO::ilm);
  mb50NCKFMASHTO.def("ilmm", &minerals::mb50NCKFMASHTO::ilmm);
  mb50NCKFMASHTO.def("ep", &minerals::mb50NCKFMASHTO::ep);
  mb50NCKFMASHTO.def("bi", &minerals::mb50NCKFMASHTO::bi);
  mb50NCKFMASHTO.def("mu", &minerals::mb50NCKFMASHTO::mu);
  mb50NCKFMASHTO.def("chl", &minerals::mb50NCKFMASHTO::chl);
  auto SLB_2011 = catalog.def_submodule("SLB_2011");
  SLB_2011.def("c2c_pyroxene", &minerals::SLB_2011::c2c_pyroxene);
  SLB_2011.def("ca_ferrite_structured_phase",
               &minerals::SLB_2011::ca_ferrite_structured_phase);
  SLB_2011.def("clinopyroxene", &minerals::SLB_2011::clinopyroxene);
  SLB_2011.def("garnet", &minerals::SLB_2011::garnet);
  SLB_2011.def("akimotoite", &minerals::SLB_2011::akimotoite);
  SLB_2011.def("ferropericlase", &minerals::SLB_2011::ferropericlase);
  SLB_2011.def("mg_fe_olivine", &minerals::SLB_2011::mg_fe_olivine);
  SLB_2011.def("orthopyroxene", &minerals::SLB_2011::orthopyroxene);
  SLB_2011.def("plagioclase", &minerals::SLB_2011::plagioclase);
  SLB_2011.def("post_perovskite", &minerals::SLB_2011::post_perovskite);
  SLB_2011.def("mg_fe_perovskite", &minerals::SLB_2011::mg_fe_perovskite);
  SLB_2011.def("mg_fe_ringwoodite", &minerals::SLB_2011::mg_fe_ringwoodite);
  SLB_2011.def("mg_fe_aluminous_spinel",
               &minerals::SLB_2011::mg_fe_aluminous_spinel);
  SLB_2011.def("mg_fe_wadsleyite", &minerals::SLB_2011::mg_fe_wadsleyite);
  SLB_2011.def("anorthite", &minerals::SLB_2011::anorthite);
  SLB_2011.def("albite", &minerals::SLB_2011::albite);
  SLB_2011.def("spinel", &minerals::SLB_2011::spinel);
  SLB_2011.def("hercynite", &minerals::SLB_2011::hercynite);
  SLB_2011.def("forsterite", &minerals::SLB_2011::forsterite);
  SLB_2011.def("fayalite", &minerals::SLB_2011::fayalite);
  SLB_2011.def("mg_wadsleyite", &minerals::SLB_2011::mg_wadsleyite);
  SLB_2011.def("fe_wadsleyite", &minerals::SLB_2011::fe_wadsleyite);
  SLB_2011.def("mg_ringwoodite", &minerals::SLB_2011::mg_ringwoodite);
  SLB_2011.def("fe_ringwoodite", &minerals::SLB_2011::fe_ringwoodite);
  SLB_2011.def("enstatite", &minerals::SLB_2011::enstatite);
  SLB_2011.def("ferrosilite", &minerals::SLB_2011::ferrosilite);
  SLB_2011.def("mg_tschermaks", &minerals::SLB_2011::mg_tschermaks);
  SLB_2011.def("ortho_diopside", &minerals::SLB_2011::ortho_diopside);
  SLB_2011.def("diopside", &minerals::SLB_2011::diopside);
  SLB_2011.def("hedenbergite", &minerals::SLB_2011::hedenbergite);
  SLB_2011.def("clinoenstatite", &minerals::SLB_2011::clinoenstatite);
  SLB_2011.def("ca_tschermaks", &minerals::SLB_2011::ca_tschermaks);
  SLB_2011.def("jadeite", &minerals::SLB_2011::jadeite);
  SLB_2011.def("hp_clinoenstatite", &minerals::SLB_2011::hp_clinoenstatite);
  SLB_2011.def("hp_clinoferrosilite", &minerals::SLB_2011::hp_clinoferrosilite);
  SLB_2011.def("ca_perovskite", &minerals::SLB_2011::ca_perovskite);
  SLB_2011.def("mg_akimotoite", &minerals::SLB_2011::mg_akimotoite);
  SLB_2011.def("fe_akimotoite", &minerals::SLB_2011::fe_akimotoite);
  SLB_2011.def("corundum", &minerals::SLB_2011::corundum);
  SLB_2011.def("pyrope", &minerals::SLB_2011::pyrope);
  SLB_2011.def("almandine", &minerals::SLB_2011::almandine);
  SLB_2011.def("grossular", &minerals::SLB_2011::grossular);
  SLB_2011.def("mg_majorite", &minerals::SLB_2011::mg_majorite);
  SLB_2011.def("jd_majorite", &minerals::SLB_2011::jd_majorite);
  SLB_2011.def("quartz", &minerals::SLB_2011::quartz);
  SLB_2011.def("coesite", &minerals::SLB_2011::coesite);
  SLB_2011.def("stishovite", &minerals::SLB_2011::stishovite);
  SLB_2011.def("seifertite", &minerals::SLB_2011::seifertite);
  SLB_2011.def("mg_perovskite", &minerals::SLB_2011::mg_perovskite);
  SLB_2011.def("fe_perovskite", &minerals::SLB_2011::fe_perovskite);
  SLB_2011.def("al_perovskite", &minerals::SLB_2011::al_perovskite);
  SLB_2011.def("mg_post_perovskite", &minerals::SLB_2011::mg_post_perovskite);
  SLB_2011.def("fe_post_perovskite", &minerals::SLB_2011::fe_post_perovskite);
  SLB_2011.def("al_post_perovskite", &minerals::SLB_2011::al_post_perovskite);
  SLB_2011.def("periclase", &minerals::SLB_2011::periclase);
  SLB_2011.def("wuestite", &minerals::SLB_2011::wuestite);
  SLB_2011.def("mg_ca_ferrite", &minerals::SLB_2011::mg_ca_ferrite);
  SLB_2011.def("fe_ca_ferrite", &minerals::SLB_2011::fe_ca_ferrite);
  SLB_2011.def("na_ca_ferrite", &minerals::SLB_2011::na_ca_ferrite);
  SLB_2011.def("kyanite", &minerals::SLB_2011::kyanite);
  SLB_2011.def("nepheline", &minerals::SLB_2011::nepheline);
  SLB_2011.def("ab", &minerals::SLB_2011::ab);
  SLB_2011.def("an", &minerals::SLB_2011::an);
  SLB_2011.def("sp", &minerals::SLB_2011::sp);
  SLB_2011.def("hc", &minerals::SLB_2011::hc);
  SLB_2011.def("fo", &minerals::SLB_2011::fo);
  SLB_2011.def("fa", &minerals::SLB_2011::fa);
  SLB_2011.def("mgwa", &minerals::SLB_2011::mgwa);
  SLB_2011.def("fewa", &minerals::SLB_2011::fewa);
  SLB_2011.def("mgri", &minerals::SLB_2011::mgri);
  SLB_2011.def("feri", &minerals::SLB_2011::feri);
  SLB_2011.def("en", &minerals::SLB_2011::en);
  SLB_2011.def("fs", &minerals::SLB_2011::fs);
  SLB_2011.def("mgts", &minerals::SLB_2011::mgts);
  SLB_2011.def("odi", &minerals::SLB_2011::odi);
  SLB_2011.def("di", &minerals::SLB_2011::di);
  SLB_2011.def("he", &minerals::SLB_2011::he);
  SLB_2011.def("cen", &minerals::SLB_2011::cen);
  SLB_2011.def("cats", &minerals::SLB_2011::cats);
  SLB_2011.def("jd", &minerals::SLB_2011::jd);
  SLB_2011.def("mgc2", &minerals::SLB_2011::mgc2);
  SLB_2011.def("fec2", &minerals::SLB_2011::fec2);
  SLB_2011.def("hpcen", &minerals::SLB_2011::hpcen);
  SLB_2011.def("hpcfs", &minerals::SLB_2011::hpcfs);
  SLB_2011.def("mgpv", &minerals::SLB_2011::mgpv);
  SLB_2011.def("mg_bridgmanite", &minerals::SLB_2011::mg_bridgmanite);
  SLB_2011.def("fepv", &minerals::SLB_2011::fepv);
  SLB_2011.def("fe_bridgmanite", &minerals::SLB_2011::fe_bridgmanite);
  SLB_2011.def("alpv", &minerals::SLB_2011::alpv);
  SLB_2011.def("capv", &minerals::SLB_2011::capv);
  SLB_2011.def("mgil", &minerals::SLB_2011::mgil);
  SLB_2011.def("feil", &minerals::SLB_2011::feil);
  SLB_2011.def("co", &minerals::SLB_2011::co);
  SLB_2011.def("py", &minerals::SLB_2011::py);
  SLB_2011.def("al", &minerals::SLB_2011::al);
  SLB_2011.def("gr", &minerals::SLB_2011::gr);
  SLB_2011.def("mgmj", &minerals::SLB_2011::mgmj);
  SLB_2011.def("jdmj", &minerals::SLB_2011::jdmj);
  SLB_2011.def("qtz", &minerals::SLB_2011::qtz);
  SLB_2011.def("coes", &minerals::SLB_2011::coes);
  SLB_2011.def("st", &minerals::SLB_2011::st);
  SLB_2011.def("seif", &minerals::SLB_2011::seif);
  SLB_2011.def("mppv", &minerals::SLB_2011::mppv);
  SLB_2011.def("fppv", &minerals::SLB_2011::fppv);
  SLB_2011.def("appv", &minerals::SLB_2011::appv);
  SLB_2011.def("pe", &minerals::SLB_2011::pe);
  SLB_2011.def("wu", &minerals::SLB_2011::wu);
  SLB_2011.def("mgcf", &minerals::SLB_2011::mgcf);
  SLB_2011.def("fecf", &minerals::SLB_2011::fecf);
  SLB_2011.def("nacf", &minerals::SLB_2011::nacf);
  SLB_2011.def("ky", &minerals::SLB_2011::ky);
  SLB_2011.def("neph", &minerals::SLB_2011::neph);
  SLB_2011.def("c2c", &minerals::SLB_2011::c2c);
  SLB_2011.def("cf", &minerals::SLB_2011::cf);
  SLB_2011.def("cpx", &minerals::SLB_2011::cpx);
  SLB_2011.def("gt", &minerals::SLB_2011::gt);
  SLB_2011.def("il", &minerals::SLB_2011::il);
  SLB_2011.def("ilmenite_group", &minerals::SLB_2011::ilmenite_group);
  SLB_2011.def("mw", &minerals::SLB_2011::mw);
  SLB_2011.def("magnesiowuestite", &minerals::SLB_2011::magnesiowuestite);
  SLB_2011.def("ol", &minerals::SLB_2011::ol);
  SLB_2011.def("opx", &minerals::SLB_2011::opx);
  SLB_2011.def("plag", &minerals::SLB_2011::plag);
  SLB_2011.def("ppv", &minerals::SLB_2011::ppv);
  SLB_2011.def("pv", &minerals::SLB_2011::pv);
  SLB_2011.def("mg_fe_bridgmanite", &minerals::SLB_2011::mg_fe_bridgmanite);
  SLB_2011.def("mg_fe_silicate_perovskite",
               &minerals::SLB_2011::mg_fe_silicate_perovskite);
  SLB_2011.def("ri", &minerals::SLB_2011::ri);
  SLB_2011.def("spinel_group", &minerals::SLB_2011::spinel_group);
  SLB_2011.def("wa", &minerals::SLB_2011::wa);
  SLB_2011.def("spinelloid_III", &minerals::SLB_2011::spinelloid_III);
  SLB_2011.def("pyrope_grossular", &minerals::SLB_2011::pyrope_grossular);
  SLB_2011.def("mg_fe_bridgmanite_binary",
               &minerals::SLB_2011::mg_fe_bridgmanite_binary);
  auto JH_2015 = catalog.def_submodule("JH_2015");
  JH_2015.def("cen", &minerals::JH_2015::cen);
  JH_2015.def("ferropericlase", &minerals::JH_2015::ferropericlase);
  JH_2015.def("plagioclase", &minerals::JH_2015::plagioclase);
  JH_2015.def("clinopyroxene", &minerals::JH_2015::clinopyroxene);
  JH_2015.def("cfs", &minerals::JH_2015::cfs);
  JH_2015.def("crdi", &minerals::JH_2015::crdi);
  JH_2015.def("cess", &minerals::JH_2015::cess);
  JH_2015.def("cfm", &minerals::JH_2015::cfm);
  JH_2015.def("olivine", &minerals::JH_2015::olivine);
  JH_2015.def("spinel", &minerals::JH_2015::spinel);
  JH_2015.def("garnet", &minerals::JH_2015::garnet);
  JH_2015.def("orthopyroxene", &minerals::JH_2015::orthopyroxene);
  JH_2015.def("fm", &minerals::JH_2015::fm);
  JH_2015.def("odi", &minerals::JH_2015::odi);
  JH_2015.def("cren", &minerals::JH_2015::cren);
  JH_2015.def("mess", &minerals::JH_2015::mess);
  JH_2015.def("mg_fe_orthopyroxene", &minerals::JH_2015::mg_fe_orthopyroxene);
  auto mp50NCKFMASHTO = catalog.def_submodule("mp50NCKFMASHTO");
  mp50NCKFMASHTO.def("hem_nood", &minerals::mp50NCKFMASHTO::hem_nood);
  mp50NCKFMASHTO.def("ilm_nood", &minerals::mp50NCKFMASHTO::ilm_nood);
  mp50NCKFMASHTO.def("mt_nood", &minerals::mp50NCKFMASHTO::mt_nood);
  mp50NCKFMASHTO.def("kho", &minerals::mp50NCKFMASHTO::kho);
  mp50NCKFMASHTO.def("q4L", &minerals::mp50NCKFMASHTO::q4L);
  mp50NCKFMASHTO.def("slL", &minerals::mp50NCKFMASHTO::slL);
  mp50NCKFMASHTO.def("fo2L", &minerals::mp50NCKFMASHTO::fo2L);
  mp50NCKFMASHTO.def("fa2L", &minerals::mp50NCKFMASHTO::fa2L);
  mp50NCKFMASHTO.def("anC", &minerals::mp50NCKFMASHTO::anC);
  mp50NCKFMASHTO.def("mut", &minerals::mp50NCKFMASHTO::mut);
  mp50NCKFMASHTO.def("celt", &minerals::mp50NCKFMASHTO::celt);
  mp50NCKFMASHTO.def("fcelt", &minerals::mp50NCKFMASHTO::fcelt);
  mp50NCKFMASHTO.def("pat", &minerals::mp50NCKFMASHTO::pat);
  mp50NCKFMASHTO.def("fmu", &minerals::mp50NCKFMASHTO::fmu);
  mp50NCKFMASHTO.def("mat", &minerals::mp50NCKFMASHTO::mat);
  mp50NCKFMASHTO.def("annm", &minerals::mp50NCKFMASHTO::annm);
  mp50NCKFMASHTO.def("obi", &minerals::mp50NCKFMASHTO::obi);
  mp50NCKFMASHTO.def("tbi", &minerals::mp50NCKFMASHTO::tbi);
  mp50NCKFMASHTO.def("fbi", &minerals::mp50NCKFMASHTO::fbi);
  mp50NCKFMASHTO.def("fm", &minerals::mp50NCKFMASHTO::fm);
  mp50NCKFMASHTO.def("fopx", &minerals::mp50NCKFMASHTO::fopx);
  mp50NCKFMASHTO.def("odi", &minerals::mp50NCKFMASHTO::odi);
  mp50NCKFMASHTO.def("fspm", &minerals::mp50NCKFMASHTO::fspm);
  mp50NCKFMASHTO.def("spro", &minerals::mp50NCKFMASHTO::spro);
  mp50NCKFMASHTO.def("ospr", &minerals::mp50NCKFMASHTO::ospr);
  mp50NCKFMASHTO.def("mstm", &minerals::mp50NCKFMASHTO::mstm);
  mp50NCKFMASHTO.def("msto", &minerals::mp50NCKFMASHTO::msto);
  mp50NCKFMASHTO.def("mstt", &minerals::mp50NCKFMASHTO::mstt);
  mp50NCKFMASHTO.def("ochl1", &minerals::mp50NCKFMASHTO::ochl1);
  mp50NCKFMASHTO.def("ochl4", &minerals::mp50NCKFMASHTO::ochl4);
  mp50NCKFMASHTO.def("f3clin", &minerals::mp50NCKFMASHTO::f3clin);
  mp50NCKFMASHTO.def("ctdo", &minerals::mp50NCKFMASHTO::ctdo);
  mp50NCKFMASHTO.def("oilm", &minerals::mp50NCKFMASHTO::oilm);
  mp50NCKFMASHTO.def("dilm", &minerals::mp50NCKFMASHTO::dilm);
  mp50NCKFMASHTO.def("dhem", &minerals::mp50NCKFMASHTO::dhem);
  mp50NCKFMASHTO.def("imt", &minerals::mp50NCKFMASHTO::imt);
  mp50NCKFMASHTO.def("dmt", &minerals::mp50NCKFMASHTO::dmt);
  mp50NCKFMASHTO.def("g", &minerals::mp50NCKFMASHTO::g);
  mp50NCKFMASHTO.def("liq", &minerals::mp50NCKFMASHTO::liq);
  mp50NCKFMASHTO.def("pl4tr", &minerals::mp50NCKFMASHTO::pl4tr);
  mp50NCKFMASHTO.def("k4tr", &minerals::mp50NCKFMASHTO::k4tr);
  mp50NCKFMASHTO.def("plc", &minerals::mp50NCKFMASHTO::plc);
  mp50NCKFMASHTO.def("ksp", &minerals::mp50NCKFMASHTO::ksp);
  mp50NCKFMASHTO.def("ep", &minerals::mp50NCKFMASHTO::ep);
  mp50NCKFMASHTO.def("ma", &minerals::mp50NCKFMASHTO::ma);
  mp50NCKFMASHTO.def("mu", &minerals::mp50NCKFMASHTO::mu);
  mp50NCKFMASHTO.def("bi", &minerals::mp50NCKFMASHTO::bi);
  mp50NCKFMASHTO.def("opx", &minerals::mp50NCKFMASHTO::opx);
  mp50NCKFMASHTO.def("sa", &minerals::mp50NCKFMASHTO::sa);
  mp50NCKFMASHTO.def("cd", &minerals::mp50NCKFMASHTO::cd);
  mp50NCKFMASHTO.def("st", &minerals::mp50NCKFMASHTO::st);
  mp50NCKFMASHTO.def("chl", &minerals::mp50NCKFMASHTO::chl);
  mp50NCKFMASHTO.def("ctd", &minerals::mp50NCKFMASHTO::ctd);
  mp50NCKFMASHTO.def("sp", &minerals::mp50NCKFMASHTO::sp);
  mp50NCKFMASHTO.def("ilmm", &minerals::mp50NCKFMASHTO::ilmm);
  mp50NCKFMASHTO.def("ilm", &minerals::mp50NCKFMASHTO::ilm);
  mp50NCKFMASHTO.def("mt1", &minerals::mp50NCKFMASHTO::mt1);
  auto SLB_2024 = catalog.def_submodule("SLB_2024");
  SLB_2024.attr("phase_aliases") = minerals::SLB_2024::phase_aliases();
  SLB_2024.def("ab", &minerals::SLB_2024::ab);
  SLB_2024.def("acm", &minerals::SLB_2024::acm);
  SLB_2024.def("al", &minerals::SLB_2024::al);
  SLB_2024.def("alpv", &minerals::SLB_2024::alpv);
  SLB_2024.def("an", &minerals::SLB_2024::an);
  SLB_2024.def("anao", &minerals::SLB_2024::anao);
  SLB_2024.def("andr", &minerals::SLB_2024::andr);
  SLB_2024.def("apbo", &minerals::SLB_2024::apbo);
  SLB_2024.def("appv", &minerals::SLB_2024::appv);
  SLB_2024.def("capv", &minerals::SLB_2024::capv);
  SLB_2024.def("cats", &minerals::SLB_2024::cats);
  SLB_2024.def("cen", &minerals::SLB_2024::cen);
  SLB_2024.def("co", &minerals::SLB_2024::co);
  SLB_2024.def("coes", &minerals::SLB_2024::coes);
  SLB_2024.def("cppv", &minerals::SLB_2024::cppv);
  SLB_2024.def("crcf", &minerals::SLB_2024::crcf);
  SLB_2024.def("crpv", &minerals::SLB_2024::crpv);
  SLB_2024.def("di", &minerals::SLB_2024::di);
  SLB_2024.def("en", &minerals::SLB_2024::en);
  SLB_2024.def("esk", &minerals::SLB_2024::esk);
  SLB_2024.def("fa", &minerals::SLB_2024::fa);
  SLB_2024.def("fapv", &minerals::SLB_2024::fapv);
  SLB_2024.def("fea", &minerals::SLB_2024::fea);
  SLB_2024.def("fec2", &minerals::SLB_2024::fec2);
  SLB_2024.def("fecf", &minerals::SLB_2024::fecf);
  SLB_2024.def("fee", &minerals::SLB_2024::fee);
  SLB_2024.def("feg", &minerals::SLB_2024::feg);
  SLB_2024.def("feil", &minerals::SLB_2024::feil);
  SLB_2024.def("fepv", &minerals::SLB_2024::fepv);
  SLB_2024.def("feri", &minerals::SLB_2024::feri);
  SLB_2024.def("fewa", &minerals::SLB_2024::fewa);
  SLB_2024.def("fnal", &minerals::SLB_2024::fnal);
  SLB_2024.def("fo", &minerals::SLB_2024::fo);
  SLB_2024.def("fppv", &minerals::SLB_2024::fppv);
  SLB_2024.def("fs", &minerals::SLB_2024::fs);
  SLB_2024.def("gr", &minerals::SLB_2024::gr);
  SLB_2024.def("hc", &minerals::SLB_2024::hc);
  SLB_2024.def("he", &minerals::SLB_2024::he);
  SLB_2024.def("hem", &minerals::SLB_2024::hem);
  SLB_2024.def("hepv", &minerals::SLB_2024::hepv);
  SLB_2024.def("hlpv", &minerals::SLB_2024::hlpv);
  SLB_2024.def("hmag", &minerals::SLB_2024::hmag);
  SLB_2024.def("hppv", &minerals::SLB_2024::hppv);
  SLB_2024.def("jd", &minerals::SLB_2024::jd);
  SLB_2024.def("knor", &minerals::SLB_2024::knor);
  SLB_2024.def("ky", &minerals::SLB_2024::ky);
  SLB_2024.def("lppv", &minerals::SLB_2024::lppv);
  SLB_2024.def("mag", &minerals::SLB_2024::mag);
  SLB_2024.def("mgc2", &minerals::SLB_2024::mgc2);
  SLB_2024.def("mgcf", &minerals::SLB_2024::mgcf);
  SLB_2024.def("mgil", &minerals::SLB_2024::mgil);
  SLB_2024.def("mgmj", &minerals::SLB_2024::mgmj);
  SLB_2024.def("mgpv", &minerals::SLB_2024::mgpv);
  SLB_2024.def("mgri", &minerals::SLB_2024::mgri);
  SLB_2024.def("mgts", &minerals::SLB_2024::mgts);
  SLB_2024.def("mgwa", &minerals::SLB_2024::mgwa);
  SLB_2024.def("mnal", &minerals::SLB_2024::mnal);
  SLB_2024.def("mppv", &minerals::SLB_2024::mppv);
  SLB_2024.def("nacf", &minerals::SLB_2024::nacf);
  SLB_2024.def("namj", &minerals::SLB_2024::namj);
  SLB_2024.def("neph", &minerals::SLB_2024::neph);
  SLB_2024.def("nnal", &minerals::SLB_2024::nnal);
  SLB_2024.def("odi", &minerals::SLB_2024::odi);
  SLB_2024.def("pe", &minerals::SLB_2024::pe);
  SLB_2024.def("picr", &minerals::SLB_2024::picr);
  SLB_2024.def("pwo", &minerals::SLB_2024::pwo);
  SLB_2024.def("py", &minerals::SLB_2024::py);
  SLB_2024.def("qtz", &minerals::SLB_2024::qtz);
  SLB_2024.def("smag", &minerals::SLB_2024::smag);
  SLB_2024.def("sp", &minerals::SLB_2024::sp);
  SLB_2024.def("st", &minerals::SLB_2024::st);
  SLB_2024.def("wo", &minerals::SLB_2024::wo);
  SLB_2024.def("wu", &minerals::SLB_2024::wu);
  SLB_2024.def("wuls", &minerals::SLB_2024::wuls);
  SLB_2024.def("c2c_pyroxene", &minerals::SLB_2024::c2c_pyroxene);
  SLB_2024.def("calcium_ferrite_structured_phase",
               &minerals::SLB_2024::calcium_ferrite_structured_phase);
  SLB_2024.def("clinopyroxene", &minerals::SLB_2024::clinopyroxene);
  SLB_2024.def("garnet", &minerals::SLB_2024::garnet);
  SLB_2024.def("ilmenite", &minerals::SLB_2024::ilmenite);
  SLB_2024.def("ferropericlase", &minerals::SLB_2024::ferropericlase);
  SLB_2024.def("ferropericlase_relaxed",
               &minerals::SLB_2024::ferropericlase_relaxed);
  SLB_2024.def("new_aluminous_phase", &minerals::SLB_2024::new_aluminous_phase);
  SLB_2024.def("olivine", &minerals::SLB_2024::olivine);
  SLB_2024.def("orthopyroxene", &minerals::SLB_2024::orthopyroxene);
  SLB_2024.def("plagioclase", &minerals::SLB_2024::plagioclase);
  SLB_2024.def("post_perovskite", &minerals::SLB_2024::post_perovskite);
  SLB_2024.def("bridgmanite", &minerals::SLB_2024::bridgmanite);
  SLB_2024.def("bridgmanite_relaxed", &minerals::SLB_2024::bridgmanite_relaxed);
  SLB_2024.def("ringwoodite", &minerals::SLB_2024::ringwoodite);
  SLB_2024.def("mg_fe_aluminous_spinel",
               &minerals::SLB_2024::mg_fe_aluminous_spinel);
  SLB_2024.def("wadsleyite", &minerals::SLB_2024::wadsleyite);
  SLB_2024.def("albite", &minerals::SLB_2024::albite);
  SLB_2024.def("acmite", &minerals::SLB_2024::acmite);
  SLB_2024.def("almandine", &minerals::SLB_2024::almandine);
  SLB_2024.def("al_perovskite", &minerals::SLB_2024::al_perovskite);
  SLB_2024.def("anorthite", &minerals::SLB_2024::anorthite);
  SLB_2024.def("alpha_nao2_phase", &minerals::SLB_2024::alpha_nao2_phase);
  SLB_2024.def("grossular", &minerals::SLB_2024::grossular);
  SLB_2024.def("alpha_pbo_2_sio_2", &minerals::SLB_2024::alpha_pbo_2_sio_2);
  SLB_2024.def("al_post_perovskite", &minerals::SLB_2024::al_post_perovskite);
  SLB_2024.def("ca_perovskite", &minerals::SLB_2024::ca_perovskite);
  SLB_2024.def("lime_tschermak", &minerals::SLB_2024::lime_tschermak);
  SLB_2024.def("clinoenstatite", &minerals::SLB_2024::clinoenstatite);
  SLB_2024.def("corundum", &minerals::SLB_2024::corundum);
  SLB_2024.def("coesite", &minerals::SLB_2024::coesite);
  SLB_2024.def("cr_post_perovskite", &minerals::SLB_2024::cr_post_perovskite);
  SLB_2024.def("cr_ca_ferrite", &minerals::SLB_2024::cr_ca_ferrite);
  SLB_2024.def("cr_perovskite", &minerals::SLB_2024::cr_perovskite);
  SLB_2024.def("diopside", &minerals::SLB_2024::diopside);
  SLB_2024.def("enstatite", &minerals::SLB_2024::enstatite);
  SLB_2024.def("eskolaite", &minerals::SLB_2024::eskolaite);
  SLB_2024.def("fayalite", &minerals::SLB_2024::fayalite);
  SLB_2024.def("fealo3_perovskite_hs",
               &minerals::SLB_2024::fealo3_perovskite_hs);
  SLB_2024.def("alpha_bcc_iron", &minerals::SLB_2024::alpha_bcc_iron);
  SLB_2024.def("hp_clinoferrosilite", &minerals::SLB_2024::hp_clinoferrosilite);
  SLB_2024.def("fe_ca_ferrite", &minerals::SLB_2024::fe_ca_ferrite);
  SLB_2024.def("epsilon_hcp_iron", &minerals::SLB_2024::epsilon_hcp_iron);
  SLB_2024.def("gamma_fcc_iron", &minerals::SLB_2024::gamma_fcc_iron);
  SLB_2024.def("fe_akimotoite", &minerals::SLB_2024::fe_akimotoite);
  SLB_2024.def("fe_perovskite", &minerals::SLB_2024::fe_perovskite);
  SLB_2024.def("fe_ringwoodite", &minerals::SLB_2024::fe_ringwoodite);
  SLB_2024.def("fe_wadsleyite", &minerals::SLB_2024::fe_wadsleyite);
  SLB_2024.def("fe_nal_phase", &minerals::SLB_2024::fe_nal_phase);
  SLB_2024.def("forsterite", &minerals::SLB_2024::forsterite);
  SLB_2024.def("fe_postperovskite", &minerals::SLB_2024::fe_postperovskite);
  SLB_2024.def("ferrosilite", &minerals::SLB_2024::ferrosilite);
  SLB_2024.def("hercynite", &minerals::SLB_2024::hercynite);
  SLB_2024.def("hedenbergite", &minerals::SLB_2024::hedenbergite);
  SLB_2024.def("hematite", &minerals::SLB_2024::hematite);
  SLB_2024.def("fe2o3_perovskite_hs", &minerals::SLB_2024::fe2o3_perovskite_hs);
  SLB_2024.def("fe2o3_perovskite_ls", &minerals::SLB_2024::fe2o3_perovskite_ls);
  SLB_2024.def("high_pressure_magnetit",
               &minerals::SLB_2024::high_pressure_magnetit);
  SLB_2024.def("hs_fe2o3_post_perovski",
               &minerals::SLB_2024::hs_fe2o3_post_perovski);
  SLB_2024.def("jadeite", &minerals::SLB_2024::jadeite);
  SLB_2024.def("knorringite", &minerals::SLB_2024::knorringite);
  SLB_2024.def("kyanite", &minerals::SLB_2024::kyanite);
  SLB_2024.def("ls_fe2o3_post_perovski",
               &minerals::SLB_2024::ls_fe2o3_post_perovski);
  SLB_2024.def("magnetite", &minerals::SLB_2024::magnetite);
  SLB_2024.def("hp_clinoenstatite", &minerals::SLB_2024::hp_clinoenstatite);
  SLB_2024.def("mg_ca_ferrite", &minerals::SLB_2024::mg_ca_ferrite);
  SLB_2024.def("mg_akimotoite", &minerals::SLB_2024::mg_akimotoite);
  SLB_2024.def("mg_majorite", &minerals::SLB_2024::mg_majorite);
  SLB_2024.def("mg_perovskite", &minerals::SLB_2024::mg_perovskite);
  SLB_2024.def("mg_ringwoodite", &minerals::SLB_2024::mg_ringwoodite);
  SLB_2024.def("mg_tschermaks", &minerals::SLB_2024::mg_tschermaks);
  SLB_2024.def("mg_wadsleyite", &minerals::SLB_2024::mg_wadsleyite);
  SLB_2024.def("mg_nal_phase", &minerals::SLB_2024::mg_nal_phase);
  SLB_2024.def("mg_postperovskite", &minerals::SLB_2024::mg_postperovskite);
  SLB_2024.def("na_ca_ferrite", &minerals::SLB_2024::na_ca_ferrite);
  SLB_2024.def("na_majorite", &minerals::SLB_2024::na_majorite);
  SLB_2024.def("nepheline", &minerals::SLB_2024::nepheline);
  SLB_2024.def("na_nal_phase", &minerals::SLB_2024::na_nal_phase);
  SLB_2024.def("ortho_diopside", &minerals::SLB_2024::ortho_diopside);
  SLB_2024.def("periclase", &minerals::SLB_2024::periclase);
  SLB_2024.def("pircochromite", &minerals::SLB_2024::pircochromite);
  SLB_2024.def("pseudo_wollastonite", &minerals::SLB_2024::pseudo_wollastonite);
  SLB_2024.def("pyrope", &minerals::SLB_2024::pyrope);
  SLB_2024.def("quartz", &minerals::SLB_2024::quartz);
  SLB_2024.def("spinel", &minerals::SLB_2024::spinel);
  SLB_2024.def("stishovite", &minerals::SLB_2024::stishovite);
  SLB_2024.def("wollastonite", &minerals::SLB_2024::wollastonite);
  SLB_2024.def("wustite", &minerals::SLB_2024::wustite);
  SLB_2024.def("wustite_low_spin", &minerals::SLB_2024::wustite_low_spin);
  SLB_2024.def("c2c", &minerals::SLB_2024::c2c);
  SLB_2024.def("cf", &minerals::SLB_2024::cf);
  SLB_2024.def("cpx", &minerals::SLB_2024::cpx);
  SLB_2024.def("gt", &minerals::SLB_2024::gt);
  SLB_2024.def("il", &minerals::SLB_2024::il);
  SLB_2024.def("mw", &minerals::SLB_2024::mw);
  SLB_2024.def("nal", &minerals::SLB_2024::nal);
  SLB_2024.def("ol", &minerals::SLB_2024::ol);
  SLB_2024.def("opx", &minerals::SLB_2024::opx);
  SLB_2024.def("plg", &minerals::SLB_2024::plg);
  SLB_2024.def("ppv", &minerals::SLB_2024::ppv);
  SLB_2024.def("pv", &minerals::SLB_2024::pv);
  SLB_2024.def("ri", &minerals::SLB_2024::ri);
  SLB_2024.def("wa", &minerals::SLB_2024::wa);
  auto ig50NCKFMASHTOCr = catalog.def_submodule("ig50NCKFMASHTOCr");
  ig50NCKFMASHTOCr.def("cats_nood", &minerals::ig50NCKFMASHTOCr::cats_nood);
  ig50NCKFMASHTOCr.def("hem_nood", &minerals::ig50NCKFMASHTOCr::hem_nood);
  ig50NCKFMASHTOCr.def("herc_nood", &minerals::ig50NCKFMASHTOCr::herc_nood);
  ig50NCKFMASHTOCr.def("ilm_nood", &minerals::ig50NCKFMASHTOCr::ilm_nood);
  ig50NCKFMASHTOCr.def("sp_nood", &minerals::ig50NCKFMASHTOCr::sp_nood);
  ig50NCKFMASHTOCr.def("qfL", &minerals::ig50NCKFMASHTOCr::qfL);
  ig50NCKFMASHTOCr.def("slfL", &minerals::ig50NCKFMASHTOCr::slfL);
  ig50NCKFMASHTOCr.def("wofL", &minerals::ig50NCKFMASHTOCr::wofL);
  ig50NCKFMASHTOCr.def("fofL", &minerals::ig50NCKFMASHTOCr::fofL);
  ig50NCKFMASHTOCr.def("fafL", &minerals::ig50NCKFMASHTOCr::fafL);
  ig50NCKFMASHTOCr.def("jdfL", &minerals::ig50NCKFMASHTOCr::jdfL);
  ig50NCKFMASHTOCr.def("hmfL", &minerals::ig50NCKFMASHTOCr::hmfL);
  ig50NCKFMASHTOCr.def("ekfL", &minerals::ig50NCKFMASHTOCr::ekfL);
  ig50NCKFMASHTOCr.def("tifL", &minerals::ig50NCKFMASHTOCr::tifL);
  ig50NCKFMASHTOCr.def("kjfL", &minerals::ig50NCKFMASHTOCr::kjfL);
  ig50NCKFMASHTOCr.def("abhI", &minerals::ig50NCKFMASHTOCr::abhI);
  ig50NCKFMASHTOCr.def("anC", &minerals::ig50NCKFMASHTOCr::anC);
  ig50NCKFMASHTOCr.def("cfm", &minerals::ig50NCKFMASHTOCr::cfm);
  ig50NCKFMASHTOCr.def("mam", &minerals::ig50NCKFMASHTOCr::mam);
  ig50NCKFMASHTOCr.def("fmu", &minerals::ig50NCKFMASHTOCr::fmu);
  ig50NCKFMASHTOCr.def("annm", &minerals::ig50NCKFMASHTOCr::annm);
  ig50NCKFMASHTOCr.def("obi", &minerals::ig50NCKFMASHTOCr::obi);
  ig50NCKFMASHTOCr.def("tbi", &minerals::ig50NCKFMASHTOCr::tbi);
  ig50NCKFMASHTOCr.def("fbi", &minerals::ig50NCKFMASHTOCr::fbi);
  ig50NCKFMASHTOCr.def("knom", &minerals::ig50NCKFMASHTOCr::knom);
  ig50NCKFMASHTOCr.def("tig", &minerals::ig50NCKFMASHTOCr::tig);
  ig50NCKFMASHTOCr.def("fm", &minerals::ig50NCKFMASHTOCr::fm);
  ig50NCKFMASHTOCr.def("odi", &minerals::ig50NCKFMASHTOCr::odi);
  ig50NCKFMASHTOCr.def("cren", &minerals::ig50NCKFMASHTOCr::cren);
  ig50NCKFMASHTOCr.def("obuf", &minerals::ig50NCKFMASHTOCr::obuf);
  ig50NCKFMASHTOCr.def("mess", &minerals::ig50NCKFMASHTOCr::mess);
  ig50NCKFMASHTOCr.def("ojd", &minerals::ig50NCKFMASHTOCr::ojd);
  ig50NCKFMASHTOCr.def("cfs", &minerals::ig50NCKFMASHTOCr::cfs);
  ig50NCKFMASHTOCr.def("crdi", &minerals::ig50NCKFMASHTOCr::crdi);
  ig50NCKFMASHTOCr.def("cess", &minerals::ig50NCKFMASHTOCr::cess);
  ig50NCKFMASHTOCr.def("cbuf", &minerals::ig50NCKFMASHTOCr::cbuf);
  ig50NCKFMASHTOCr.def("cen", &minerals::ig50NCKFMASHTOCr::cen);
  ig50NCKFMASHTOCr.def("cfm_cpx", &minerals::ig50NCKFMASHTOCr::cfm_cpx);
  ig50NCKFMASHTOCr.def("kjd", &minerals::ig50NCKFMASHTOCr::kjd);
  ig50NCKFMASHTOCr.def("nsp", &minerals::ig50NCKFMASHTOCr::nsp);
  ig50NCKFMASHTOCr.def("isp", &minerals::ig50NCKFMASHTOCr::isp);
  ig50NCKFMASHTOCr.def("nhc", &minerals::ig50NCKFMASHTOCr::nhc);
  ig50NCKFMASHTOCr.def("ihc", &minerals::ig50NCKFMASHTOCr::ihc);
  ig50NCKFMASHTOCr.def("nmt", &minerals::ig50NCKFMASHTOCr::nmt);
  ig50NCKFMASHTOCr.def("imt", &minerals::ig50NCKFMASHTOCr::imt);
  ig50NCKFMASHTOCr.def("pcr", &minerals::ig50NCKFMASHTOCr::pcr);
  ig50NCKFMASHTOCr.def("qndm", &minerals::ig50NCKFMASHTOCr::qndm);
  ig50NCKFMASHTOCr.def("tsm", &minerals::ig50NCKFMASHTOCr::tsm);
  ig50NCKFMASHTOCr.def("prgm", &minerals::ig50NCKFMASHTOCr::prgm);
  ig50NCKFMASHTOCr.def("glm", &minerals::ig50NCKFMASHTOCr::glm);
  ig50NCKFMASHTOCr.def("grnm", &minerals::ig50NCKFMASHTOCr::grnm);
  ig50NCKFMASHTOCr.def("a", &minerals::ig50NCKFMASHTOCr::a);
  ig50NCKFMASHTOCr.def("b", &minerals::ig50NCKFMASHTOCr::b);
  ig50NCKFMASHTOCr.def("mrb", &minerals::ig50NCKFMASHTOCr::mrb);
  ig50NCKFMASHTOCr.def("kprg", &minerals::ig50NCKFMASHTOCr::kprg);
  ig50NCKFMASHTOCr.def("tts", &minerals::ig50NCKFMASHTOCr::tts);
  ig50NCKFMASHTOCr.def("oilm", &minerals::ig50NCKFMASHTOCr::oilm);
  ig50NCKFMASHTOCr.def("dilm", &minerals::ig50NCKFMASHTOCr::dilm);
  ig50NCKFMASHTOCr.def("dhem", &minerals::ig50NCKFMASHTOCr::dhem);
  ig50NCKFMASHTOCr.def("fl", &minerals::ig50NCKFMASHTOCr::fl);
  ig50NCKFMASHTOCr.def("pl4tr", &minerals::ig50NCKFMASHTOCr::pl4tr);
  ig50NCKFMASHTOCr.def("k4tr", &minerals::ig50NCKFMASHTOCr::k4tr);
  ig50NCKFMASHTOCr.def("pli", &minerals::ig50NCKFMASHTOCr::pli);
  ig50NCKFMASHTOCr.def("plc", &minerals::ig50NCKFMASHTOCr::plc);
  ig50NCKFMASHTOCr.def("ol", &minerals::ig50NCKFMASHTOCr::ol);
  ig50NCKFMASHTOCr.def("ksp", &minerals::ig50NCKFMASHTOCr::ksp);
  ig50NCKFMASHTOCr.def("mu", &minerals::ig50NCKFMASHTOCr::mu);
  ig50NCKFMASHTOCr.def("bi", &minerals::ig50NCKFMASHTOCr::bi);
  ig50NCKFMASHTOCr.def("g", &minerals::ig50NCKFMASHTOCr::g);
  ig50NCKFMASHTOCr.def("ep", &minerals::ig50NCKFMASHTOCr::ep);
  ig50NCKFMASHTOCr.def("cd", &minerals::ig50NCKFMASHTOCr::cd);
  ig50NCKFMASHTOCr.def("opx", &minerals::ig50NCKFMASHTOCr::opx);
  ig50NCKFMASHTOCr.def("cpx", &minerals::ig50NCKFMASHTOCr::cpx);
  ig50NCKFMASHTOCr.def("spn", &minerals::ig50NCKFMASHTOCr::spn);
  ig50NCKFMASHTOCr.def("hb", &minerals::ig50NCKFMASHTOCr::hb);
  ig50NCKFMASHTOCr.def("ilm", &minerals::ig50NCKFMASHTOCr::ilm);
  auto HPx_ds636 = catalog.def_submodule("HPx_ds636");
  HPx_ds636.def("fo", &minerals::HPx_ds636::fo);
  HPx_ds636.def("fa", &minerals::HPx_ds636::fa);
  HPx_ds636.def("teph", &minerals::HPx_ds636::teph);
  HPx_ds636.def("lrn", &minerals::HPx_ds636::lrn);
  HPx_ds636.def("mont", &minerals::HPx_ds636::mont);
  HPx_ds636.def("chum", &minerals::HPx_ds636::chum);
  HPx_ds636.def("chdr", &minerals::HPx_ds636::chdr);
  HPx_ds636.def("mwd", &minerals::HPx_ds636::mwd);
  HPx_ds636.def("fwd", &minerals::HPx_ds636::fwd);
  HPx_ds636.def("mrw", &minerals::HPx_ds636::mrw);
  HPx_ds636.def("frw", &minerals::HPx_ds636::frw);
  HPx_ds636.def("mpv", &minerals::HPx_ds636::mpv);
  HPx_ds636.def("fpv", &minerals::HPx_ds636::fpv);
  HPx_ds636.def("apv", &minerals::HPx_ds636::apv);
  HPx_ds636.def("npv", &minerals::HPx_ds636::npv);
  HPx_ds636.def("ppv", &minerals::HPx_ds636::ppv);
  HPx_ds636.def("cpv", &minerals::HPx_ds636::cpv);
  HPx_ds636.def("mak", &minerals::HPx_ds636::mak);
  HPx_ds636.def("fak", &minerals::HPx_ds636::fak);
  HPx_ds636.def("maj", &minerals::HPx_ds636::maj);
  HPx_ds636.def("nagt", &minerals::HPx_ds636::nagt);
  HPx_ds636.def("py", &minerals::HPx_ds636::py);
  HPx_ds636.def("alm", &minerals::HPx_ds636::alm);
  HPx_ds636.def("spss", &minerals::HPx_ds636::spss);
  HPx_ds636.def("gr", &minerals::HPx_ds636::gr);
  HPx_ds636.def("andr", &minerals::HPx_ds636::andr);
  HPx_ds636.def("ski", &minerals::HPx_ds636::ski);
  HPx_ds636.def("knor", &minerals::HPx_ds636::knor);
  HPx_ds636.def("uv", &minerals::HPx_ds636::uv);
  HPx_ds636.def("osma", &minerals::HPx_ds636::osma);
  HPx_ds636.def("osmm", &minerals::HPx_ds636::osmm);
  HPx_ds636.def("osfa", &minerals::HPx_ds636::osfa);
  HPx_ds636.def("vsv", &minerals::HPx_ds636::vsv);
  HPx_ds636.def("andalusite", &minerals::HPx_ds636::andalusite);
  HPx_ds636.def("ky", &minerals::HPx_ds636::ky);
  HPx_ds636.def("sill", &minerals::HPx_ds636::sill);
  HPx_ds636.def("smul", &minerals::HPx_ds636::smul);
  HPx_ds636.def("amul", &minerals::HPx_ds636::amul);
  HPx_ds636.def("tpz", &minerals::HPx_ds636::tpz);
  HPx_ds636.def("mst", &minerals::HPx_ds636::mst);
  HPx_ds636.def("fst", &minerals::HPx_ds636::fst);
  HPx_ds636.def("mnst", &minerals::HPx_ds636::mnst);
  HPx_ds636.def("mctd", &minerals::HPx_ds636::mctd);
  HPx_ds636.def("fctd", &minerals::HPx_ds636::fctd);
  HPx_ds636.def("mnctd", &minerals::HPx_ds636::mnctd);
  HPx_ds636.def("merw", &minerals::HPx_ds636::merw);
  HPx_ds636.def("spu", &minerals::HPx_ds636::spu);
  HPx_ds636.def("zo", &minerals::HPx_ds636::zo);
  HPx_ds636.def("cz", &minerals::HPx_ds636::cz);
  HPx_ds636.def("ep", &minerals::HPx_ds636::ep);
  HPx_ds636.def("fep", &minerals::HPx_ds636::fep);
  HPx_ds636.def("pmt", &minerals::HPx_ds636::pmt);
  HPx_ds636.def("law", &minerals::HPx_ds636::law);
  HPx_ds636.def("mpm", &minerals::HPx_ds636::mpm);
  HPx_ds636.def("fpm", &minerals::HPx_ds636::fpm);
  HPx_ds636.def("jgd", &minerals::HPx_ds636::jgd);
  HPx_ds636.def("geh", &minerals::HPx_ds636::geh);
  HPx_ds636.def("ak", &minerals::HPx_ds636::ak);
  HPx_ds636.def("rnk", &minerals::HPx_ds636::rnk);
  HPx_ds636.def("ty", &minerals::HPx_ds636::ty);
  HPx_ds636.def("crd", &minerals::HPx_ds636::crd);
  HPx_ds636.def("hcrd", &minerals::HPx_ds636::hcrd);
  HPx_ds636.def("fcrd", &minerals::HPx_ds636::fcrd);
  HPx_ds636.def("mncrd", &minerals::HPx_ds636::mncrd);
  HPx_ds636.def("phA", &minerals::HPx_ds636::phA);
  HPx_ds636.def("phD", &minerals::HPx_ds636::phD);
  HPx_ds636.def("phE", &minerals::HPx_ds636::phE);
  HPx_ds636.def("shB", &minerals::HPx_ds636::shB);
  HPx_ds636.def("sph", &minerals::HPx_ds636::sph);
  HPx_ds636.def("cstn", &minerals::HPx_ds636::cstn);
  HPx_ds636.def("zrc", &minerals::HPx_ds636::zrc);
  HPx_ds636.def("zrt", &minerals::HPx_ds636::zrt);
  HPx_ds636.def("tcn", &minerals::HPx_ds636::tcn);
  HPx_ds636.def("en", &minerals::HPx_ds636::en);
  HPx_ds636.def("pren", &minerals::HPx_ds636::pren);
  HPx_ds636.def("cen", &minerals::HPx_ds636::cen);
  HPx_ds636.def("hen", &minerals::HPx_ds636::hen);
  HPx_ds636.def("hfs", &minerals::HPx_ds636::hfs);
  HPx_ds636.def("fs", &minerals::HPx_ds636::fs);
  HPx_ds636.def("mgts", &minerals::HPx_ds636::mgts);
  HPx_ds636.def("di", &minerals::HPx_ds636::di);
  HPx_ds636.def("hed", &minerals::HPx_ds636::hed);
  HPx_ds636.def("jd", &minerals::HPx_ds636::jd);
  HPx_ds636.def("kjd", &minerals::HPx_ds636::kjd);
  HPx_ds636.def("acm", &minerals::HPx_ds636::acm);
  HPx_ds636.def("kos", &minerals::HPx_ds636::kos);
  HPx_ds636.def("cats", &minerals::HPx_ds636::cats);
  HPx_ds636.def("caes", &minerals::HPx_ds636::caes);
  HPx_ds636.def("rhod", &minerals::HPx_ds636::rhod);
  HPx_ds636.def("pxmn", &minerals::HPx_ds636::pxmn);
  HPx_ds636.def("wo", &minerals::HPx_ds636::wo);
  HPx_ds636.def("pswo", &minerals::HPx_ds636::pswo);
  HPx_ds636.def("wal", &minerals::HPx_ds636::wal);
  HPx_ds636.def("tr", &minerals::HPx_ds636::tr);
  HPx_ds636.def("fact", &minerals::HPx_ds636::fact);
  HPx_ds636.def("ts", &minerals::HPx_ds636::ts);
  HPx_ds636.def("parg", &minerals::HPx_ds636::parg);
  HPx_ds636.def("gl", &minerals::HPx_ds636::gl);
  HPx_ds636.def("fgl", &minerals::HPx_ds636::fgl);
  HPx_ds636.def("nyb", &minerals::HPx_ds636::nyb);
  HPx_ds636.def("rieb", &minerals::HPx_ds636::rieb);
  HPx_ds636.def("anth", &minerals::HPx_ds636::anth);
  HPx_ds636.def("fanth", &minerals::HPx_ds636::fanth);
  HPx_ds636.def("cumm", &minerals::HPx_ds636::cumm);
  HPx_ds636.def("grun", &minerals::HPx_ds636::grun);
  HPx_ds636.def("ged", &minerals::HPx_ds636::ged);
  HPx_ds636.def("spr4", &minerals::HPx_ds636::spr4);
  HPx_ds636.def("spr5", &minerals::HPx_ds636::spr5);
  HPx_ds636.def("fspr", &minerals::HPx_ds636::fspr);
  HPx_ds636.def("mcar", &minerals::HPx_ds636::mcar);
  HPx_ds636.def("fcar", &minerals::HPx_ds636::fcar);
  HPx_ds636.def("deer", &minerals::HPx_ds636::deer);
  HPx_ds636.def("mu", &minerals::HPx_ds636::mu);
  HPx_ds636.def("cel", &minerals::HPx_ds636::cel);
  HPx_ds636.def("fcel", &minerals::HPx_ds636::fcel);
  HPx_ds636.def("pa", &minerals::HPx_ds636::pa);
  HPx_ds636.def("ma", &minerals::HPx_ds636::ma);
  HPx_ds636.def("phl", &minerals::HPx_ds636::phl);
  HPx_ds636.def("ann", &minerals::HPx_ds636::ann);
  HPx_ds636.def("fbi", &minerals::HPx_ds636::fbi);
  HPx_ds636.def("obi", &minerals::HPx_ds636::obi);
  HPx_ds636.def("mnbi", &minerals::HPx_ds636::mnbi);
  HPx_ds636.def("east", &minerals::HPx_ds636::east);
  HPx_ds636.def("naph", &minerals::HPx_ds636::naph);
  HPx_ds636.def("tan", &minerals::HPx_ds636::tan);
  HPx_ds636.def("clin", &minerals::HPx_ds636::clin);
  HPx_ds636.def("ames", &minerals::HPx_ds636::ames);
  HPx_ds636.def("afchl", &minerals::HPx_ds636::afchl);
  HPx_ds636.def("daph", &minerals::HPx_ds636::daph);
  HPx_ds636.def("mnchl", &minerals::HPx_ds636::mnchl);
  HPx_ds636.def("sud", &minerals::HPx_ds636::sud);
  HPx_ds636.def("fsud", &minerals::HPx_ds636::fsud);
  HPx_ds636.def("prl", &minerals::HPx_ds636::prl);
  HPx_ds636.def("ta", &minerals::HPx_ds636::ta);
  HPx_ds636.def("fta", &minerals::HPx_ds636::fta);
  HPx_ds636.def("tats", &minerals::HPx_ds636::tats);
  HPx_ds636.def("tap", &minerals::HPx_ds636::tap);
  HPx_ds636.def("nta", &minerals::HPx_ds636::nta);
  HPx_ds636.def("minn", &minerals::HPx_ds636::minn);
  HPx_ds636.def("minm", &minerals::HPx_ds636::minm);
  HPx_ds636.def("kao", &minerals::HPx_ds636::kao);
  HPx_ds636.def("pre", &minerals::HPx_ds636::pre);
  HPx_ds636.def("fpre", &minerals::HPx_ds636::fpre);
  HPx_ds636.def("chr", &minerals::HPx_ds636::chr);
  HPx_ds636.def("liz", &minerals::HPx_ds636::liz);
  HPx_ds636.def("glt", &minerals::HPx_ds636::glt);
  HPx_ds636.def("fstp", &minerals::HPx_ds636::fstp);
  HPx_ds636.def("mstp", &minerals::HPx_ds636::mstp);
  HPx_ds636.def("atg", &minerals::HPx_ds636::atg);
  HPx_ds636.def("ab", &minerals::HPx_ds636::ab);
  HPx_ds636.def("abh", &minerals::HPx_ds636::abh);
  HPx_ds636.def("mic", &minerals::HPx_ds636::mic);
  HPx_ds636.def("san", &minerals::HPx_ds636::san);
  HPx_ds636.def("an", &minerals::HPx_ds636::an);
  HPx_ds636.def("kcm", &minerals::HPx_ds636::kcm);
  HPx_ds636.def("wa", &minerals::HPx_ds636::wa);
  HPx_ds636.def("hol", &minerals::HPx_ds636::hol);
  HPx_ds636.def("q", &minerals::HPx_ds636::q);
  HPx_ds636.def("trd", &minerals::HPx_ds636::trd);
  HPx_ds636.def("crst", &minerals::HPx_ds636::crst);
  HPx_ds636.def("coe", &minerals::HPx_ds636::coe);
  HPx_ds636.def("stv", &minerals::HPx_ds636::stv);
  HPx_ds636.def("ne", &minerals::HPx_ds636::ne);
  HPx_ds636.def("cg", &minerals::HPx_ds636::cg);
  HPx_ds636.def("cgh", &minerals::HPx_ds636::cgh);
  HPx_ds636.def("macf", &minerals::HPx_ds636::macf);
  HPx_ds636.def("mscf", &minerals::HPx_ds636::mscf);
  HPx_ds636.def("fscf", &minerals::HPx_ds636::fscf);
  HPx_ds636.def("nacf", &minerals::HPx_ds636::nacf);
  HPx_ds636.def("cacf", &minerals::HPx_ds636::cacf);
  HPx_ds636.def("manal", &minerals::HPx_ds636::manal);
  HPx_ds636.def("nanal", &minerals::HPx_ds636::nanal);
  HPx_ds636.def("msnal", &minerals::HPx_ds636::msnal);
  HPx_ds636.def("fsnal", &minerals::HPx_ds636::fsnal);
  HPx_ds636.def("canal", &minerals::HPx_ds636::canal);
  HPx_ds636.def("sdl", &minerals::HPx_ds636::sdl);
  HPx_ds636.def("kls", &minerals::HPx_ds636::kls);
  HPx_ds636.def("lc", &minerals::HPx_ds636::lc);
  HPx_ds636.def("me", &minerals::HPx_ds636::me);
  HPx_ds636.def("wrk", &minerals::HPx_ds636::wrk);
  HPx_ds636.def("lmt", &minerals::HPx_ds636::lmt);
  HPx_ds636.def("heu", &minerals::HPx_ds636::heu);
  HPx_ds636.def("stlb", &minerals::HPx_ds636::stlb);
  HPx_ds636.def("anl", &minerals::HPx_ds636::anl);
  HPx_ds636.def("lime", &minerals::HPx_ds636::lime);
  HPx_ds636.def("ru", &minerals::HPx_ds636::ru);
  HPx_ds636.def("per", &minerals::HPx_ds636::per);
  HPx_ds636.def("fper", &minerals::HPx_ds636::fper);
  HPx_ds636.def("wu", &minerals::HPx_ds636::wu);
  HPx_ds636.def("mang", &minerals::HPx_ds636::mang);
  HPx_ds636.def("cor", &minerals::HPx_ds636::cor);
  HPx_ds636.def("mcor", &minerals::HPx_ds636::mcor);
  HPx_ds636.def("hem", &minerals::HPx_ds636::hem);
  HPx_ds636.def("esk", &minerals::HPx_ds636::esk);
  HPx_ds636.def("bix", &minerals::HPx_ds636::bix);
  HPx_ds636.def("NiO", &minerals::HPx_ds636::NiO);
  HPx_ds636.def("pnt", &minerals::HPx_ds636::pnt);
  HPx_ds636.def("geik", &minerals::HPx_ds636::geik);
  HPx_ds636.def("ilm", &minerals::HPx_ds636::ilm);
  HPx_ds636.def("bdy", &minerals::HPx_ds636::bdy);
  HPx_ds636.def("bdyT", &minerals::HPx_ds636::bdyT);
  HPx_ds636.def("bdyC", &minerals::HPx_ds636::bdyC);
  HPx_ds636.def("ten", &minerals::HPx_ds636::ten);
  HPx_ds636.def("cup", &minerals::HPx_ds636::cup);
  HPx_ds636.def("sp", &minerals::HPx_ds636::sp);
  HPx_ds636.def("herc", &minerals::HPx_ds636::herc);
  HPx_ds636.def("mt", &minerals::HPx_ds636::mt);
  HPx_ds636.def("mft", &minerals::HPx_ds636::mft);
  HPx_ds636.def("qnd", &minerals::HPx_ds636::qnd);
  HPx_ds636.def("usp", &minerals::HPx_ds636::usp);
  HPx_ds636.def("picr", &minerals::HPx_ds636::picr);
  HPx_ds636.def("br", &minerals::HPx_ds636::br);
  HPx_ds636.def("dsp", &minerals::HPx_ds636::dsp);
  HPx_ds636.def("gth", &minerals::HPx_ds636::gth);
  HPx_ds636.def("cc", &minerals::HPx_ds636::cc);
  HPx_ds636.def("arag", &minerals::HPx_ds636::arag);
  HPx_ds636.def("mag", &minerals::HPx_ds636::mag);
  HPx_ds636.def("sid", &minerals::HPx_ds636::sid);
  HPx_ds636.def("rhc", &minerals::HPx_ds636::rhc);
  HPx_ds636.def("dol", &minerals::HPx_ds636::dol);
  HPx_ds636.def("ank", &minerals::HPx_ds636::ank);
  HPx_ds636.def("syv", &minerals::HPx_ds636::syv);
  HPx_ds636.def("hlt", &minerals::HPx_ds636::hlt);
  HPx_ds636.def("pyr", &minerals::HPx_ds636::pyr);
  HPx_ds636.def("trot", &minerals::HPx_ds636::trot);
  HPx_ds636.def("tro", &minerals::HPx_ds636::tro);
  HPx_ds636.def("lot", &minerals::HPx_ds636::lot);
  HPx_ds636.def("trov", &minerals::HPx_ds636::trov);
  HPx_ds636.def("any", &minerals::HPx_ds636::any);
  HPx_ds636.def("iron", &minerals::HPx_ds636::iron);
  HPx_ds636.def("Ni", &minerals::HPx_ds636::Ni);
  HPx_ds636.def("Cu", &minerals::HPx_ds636::Cu);
  HPx_ds636.def("gph", &minerals::HPx_ds636::gph);
  HPx_ds636.def("diam", &minerals::HPx_ds636::diam);
  HPx_ds636.def("S", &minerals::HPx_ds636::S);
  HPx_ds636.def("H2O", &minerals::HPx_ds636::H2O);
  HPx_ds636.def("syvL", &minerals::HPx_ds636::syvL);
  HPx_ds636.def("hltL", &minerals::HPx_ds636::hltL);
  HPx_ds636.def("perL", &minerals::HPx_ds636::perL);
  HPx_ds636.def("limL", &minerals::HPx_ds636::limL);
  HPx_ds636.def("corL", &minerals::HPx_ds636::corL);
  HPx_ds636.def("eskL", &minerals::HPx_ds636::eskL);
  HPx_ds636.def("hemL", &minerals::HPx_ds636::hemL);
  HPx_ds636.def("qL", &minerals::HPx_ds636::qL);
  HPx_ds636.def("h2oL", &minerals::HPx_ds636::h2oL);
  HPx_ds636.def("foL", &minerals::HPx_ds636::foL);
  HPx_ds636.def("faL", &minerals::HPx_ds636::faL);
  HPx_ds636.def("woL", &minerals::HPx_ds636::woL);
  HPx_ds636.def("enL", &minerals::HPx_ds636::enL);
  HPx_ds636.def("diL", &minerals::HPx_ds636::diL);
  HPx_ds636.def("silL", &minerals::HPx_ds636::silL);
  HPx_ds636.def("anL", &minerals::HPx_ds636::anL);
  HPx_ds636.def("kspL", &minerals::HPx_ds636::kspL);
  HPx_ds636.def("abL", &minerals::HPx_ds636::abL);
  HPx_ds636.def("neL", &minerals::HPx_ds636::neL);
  HPx_ds636.def("ksL", &minerals::HPx_ds636::ksL);
  HPx_ds636.def("ruL", &minerals::HPx_ds636::ruL);
  HPx_ds636.def("bdyL", &minerals::HPx_ds636::bdyL);
  HPx_ds636.def(
      "cov", []() { return covariance_dict(minerals::HPx_ds636::cov()); },
      "Return endmember zero-point energy covariances in (J/mol)². The "
      "endmember_names list gives the row and column ordering. Each call "
      "returns independent data.");
  auto ig51W24 = catalog.def_submodule("ig51W24");
  ig51W24.def("geik_nood", &minerals::ig51W24::geik_nood);
  ig51W24.def("herc_nood", &minerals::ig51W24::herc_nood);
  ig51W24.def("ilm_nood", &minerals::ig51W24::ilm_nood);
  ig51W24.def("sp_nood", &minerals::ig51W24::sp_nood);
  ig51W24.def("q3L", &minerals::ig51W24::q3L);
  ig51W24.def("sl1L", &minerals::ig51W24::sl1L);
  ig51W24.def("wo1L", &minerals::ig51W24::wo1L);
  ig51W24.def("fo2L", &minerals::ig51W24::fo2L);
  ig51W24.def("fa2L", &minerals::ig51W24::fa2L);
  ig51W24.def("nmL", &minerals::ig51W24::nmL);
  ig51W24.def("hmL", &minerals::ig51W24::hmL);
  ig51W24.def("ekL", &minerals::ig51W24::ekL);
  ig51W24.def("tiL", &minerals::ig51W24::tiL);
  ig51W24.def("kmL", &minerals::ig51W24::kmL);
  ig51W24.def("anL", &minerals::ig51W24::anL);
  ig51W24.def("ab1L", &minerals::ig51W24::ab1L);
  ig51W24.def("enL", &minerals::ig51W24::enL);
  ig51W24.def("kfL", &minerals::ig51W24::kfL);
  ig51W24.def("cfm", &minerals::ig51W24::cfm);
  ig51W24.def("tig", &minerals::ig51W24::tig);
  ig51W24.def("nsp", &minerals::ig51W24::nsp);
  ig51W24.def("isp", &minerals::ig51W24::isp);
  ig51W24.def("nhc", &minerals::ig51W24::nhc);
  ig51W24.def("ihc", &minerals::ig51W24::ihc);
  ig51W24.def("nmt", &minerals::ig51W24::nmt);
  ig51W24.def("imt", &minerals::ig51W24::imt);
  ig51W24.def("cfs", &minerals::ig51W24::cfs);
  ig51W24.def("crdi", &minerals::ig51W24::crdi);
  ig51W24.def("cess", &minerals::ig51W24::cess);
  ig51W24.def("cbuf", &minerals::ig51W24::cbuf);
  ig51W24.def("cen", &minerals::ig51W24::cen);
  ig51W24.def("cfm_cpx_W24", &minerals::ig51W24::cfm_cpx_W24);
  ig51W24.def("kjd", &minerals::ig51W24::kjd);
  ig51W24.def("fm", &minerals::ig51W24::fm);
  ig51W24.def("odi", &minerals::ig51W24::odi);
  ig51W24.def("cren", &minerals::ig51W24::cren);
  ig51W24.def("obuf", &minerals::ig51W24::obuf);
  ig51W24.def("mess", &minerals::ig51W24::mess);
  ig51W24.def("ojd", &minerals::ig51W24::ojd);
  ig51W24.def("oilm", &minerals::ig51W24::oilm);
  ig51W24.def("dilm", &minerals::ig51W24::dilm);
  ig51W24.def("ogk", &minerals::ig51W24::ogk);
  ig51W24.def("dgk", &minerals::ig51W24::dgk);
  ig51W24.def("neN", &minerals::ig51W24::neN);
  ig51W24.def("neS", &minerals::ig51W24::neS);
  ig51W24.def("neK", &minerals::ig51W24::neK);
  ig51W24.def("neO", &minerals::ig51W24::neO);
  ig51W24.def("neC", &minerals::ig51W24::neC);
  ig51W24.def("neF", &minerals::ig51W24::neF);
  ig51W24.def("nks", &minerals::ig51W24::nks);
  ig51W24.def("nlc", &minerals::ig51W24::nlc);
  ig51W24.def("fak", &minerals::ig51W24::fak);
  ig51W24.def("nml", &minerals::ig51W24::nml);
  ig51W24.def("fge", &minerals::ig51W24::fge);
  ig51W24.def("fmq", &minerals::ig51W24::fmq);
  ig51W24.def("nno", &minerals::ig51W24::nno);
  ig51W24.def("liq_W24d", &minerals::ig51W24::liq_W24d);
  ig51W24.def("ol_H18", &minerals::ig51W24::ol_H18);
  ig51W24.def("g_W24", &minerals::ig51W24::g_W24);
  ig51W24.def("spl_T21", &minerals::ig51W24::spl_T21);
  ig51W24.def("fsp_H22", &minerals::ig51W24::fsp_H22);
  ig51W24.def("cpx_W24", &minerals::ig51W24::cpx_W24);
  ig51W24.def("opx_W24", &minerals::ig51W24::opx_W24);
  ig51W24.def("ilm_W24", &minerals::ig51W24::ilm_W24);
  ig51W24.def("nph_W24", &minerals::ig51W24::nph_W24);
  ig51W24.def("kals_W24", &minerals::ig51W24::kals_W24);
  ig51W24.def("lct_W24", &minerals::ig51W24::lct_W24);
  ig51W24.def("mel_W24", &minerals::ig51W24::mel_W24);
  auto ig51G25 = catalog.def_submodule("ig51G25");
  ig51G25.def("geik_nood", &minerals::ig51G25::geik_nood);
  ig51G25.def("herc_nood", &minerals::ig51G25::herc_nood);
  ig51G25.def("ilm_nood", &minerals::ig51G25::ilm_nood);
  ig51G25.def("sp_nood", &minerals::ig51G25::sp_nood);
  ig51G25.def("q4L", &minerals::ig51G25::q4L);
  ig51G25.def("slL", &minerals::ig51G25::slL);
  ig51G25.def("wo1L", &minerals::ig51G25::wo1L);
  ig51G25.def("fo2L", &minerals::ig51G25::fo2L);
  ig51G25.def("fa2L", &minerals::ig51G25::fa2L);
  ig51G25.def("jdL", &minerals::ig51G25::jdL);
  ig51G25.def("hmL", &minerals::ig51G25::hmL);
  ig51G25.def("ekL", &minerals::ig51G25::ekL);
  ig51G25.def("tiL", &minerals::ig51G25::tiL);
  ig51G25.def("kjL", &minerals::ig51G25::kjL);
  ig51G25.def("ctL", &minerals::ig51G25::ctL);
  ig51G25.def("h2o1L", &minerals::ig51G25::h2o1L);
  ig51G25.def("qfL", &minerals::ig51G25::qfL);
  ig51G25.def("slfL", &minerals::ig51G25::slfL);
  ig51G25.def("wofL", &minerals::ig51G25::wofL);
  ig51G25.def("fofL", &minerals::ig51G25::fofL);
  ig51G25.def("fafL", &minerals::ig51G25::fafL);
  ig51G25.def("jdfL", &minerals::ig51G25::jdfL);
  ig51G25.def("hmfL", &minerals::ig51G25::hmfL);
  ig51G25.def("ekfL", &minerals::ig51G25::ekfL);
  ig51G25.def("tifL", &minerals::ig51G25::tifL);
  ig51G25.def("kjfL", &minerals::ig51G25::kjfL);
  ig51G25.def("cfm", &minerals::ig51G25::cfm);
  ig51G25.def("tig", &minerals::ig51G25::tig);
  ig51G25.def("nsp", &minerals::ig51G25::nsp);
  ig51G25.def("isp", &minerals::ig51G25::isp);
  ig51G25.def("nhc", &minerals::ig51G25::nhc);
  ig51G25.def("ihc", &minerals::ig51G25::ihc);
  ig51G25.def("nmt", &minerals::ig51G25::nmt);
  ig51G25.def("imt", &minerals::ig51G25::imt);
  ig51G25.def("cfs", &minerals::ig51G25::cfs);
  ig51G25.def("crdi", &minerals::ig51G25::crdi);
  ig51G25.def("cess", &minerals::ig51G25::cess);
  ig51G25.def("cbuf", &minerals::ig51G25::cbuf);
  ig51G25.def("cen", &minerals::ig51G25::cen);
  ig51G25.def("cfm_cpx_W24", &minerals::ig51G25::cfm_cpx_W24);
  ig51G25.def("kjd", &minerals::ig51G25::kjd);
  ig51G25.def("fm", &minerals::ig51G25::fm);
  ig51G25.def("odi", &minerals::ig51G25::odi);
  ig51G25.def("cren", &minerals::ig51G25::cren);
  ig51G25.def("obuf", &minerals::ig51G25::obuf);
  ig51G25.def("mess", &minerals::ig51G25::mess);
  ig51G25.def("ojd", &minerals::ig51G25::ojd);
  ig51G25.def("oilm", &minerals::ig51G25::oilm);
  ig51G25.def("dilm", &minerals::ig51G25::dilm);
  ig51G25.def("ogk", &minerals::ig51G25::ogk);
  ig51G25.def("dgk", &minerals::ig51G25::dgk);
  ig51G25.def("annm", &minerals::ig51G25::annm);
  ig51G25.def("obi", &minerals::ig51G25::obi);
  ig51G25.def("est", &minerals::ig51G25::est);
  ig51G25.def("tbi", &minerals::ig51G25::tbi);
  ig51G25.def("fbi", &minerals::ig51G25::fbi);
  ig51G25.def("mat", &minerals::ig51G25::mat);
  ig51G25.def("fmu", &minerals::ig51G25::fmu);
  ig51G25.def("tsm", &minerals::ig51G25::tsm);
  ig51G25.def("prgm", &minerals::ig51G25::prgm);
  ig51G25.def("glm", &minerals::ig51G25::glm);
  ig51G25.def("grnm", &minerals::ig51G25::grnm);
  ig51G25.def("a", &minerals::ig51G25::a);
  ig51G25.def("b", &minerals::ig51G25::b);
  ig51G25.def("mrb", &minerals::ig51G25::mrb);
  ig51G25.def("kprg", &minerals::ig51G25::kprg);
  ig51G25.def("tts", &minerals::ig51G25::tts);
  ig51G25.def("fmq", &minerals::ig51G25::fmq);
  ig51G25.def("nno", &minerals::ig51G25::nno);
  ig51G25.def("liq_G25w", &minerals::ig51G25::liq_G25w);
  ig51G25.def("fl_G25", &minerals::ig51G25::fl_G25);
  ig51G25.def("ol_H18", &minerals::ig51G25::ol_H18);
  ig51G25.def("g_W24", &minerals::ig51G25::g_W24);
  ig51G25.def("spl_T21", &minerals::ig51G25::spl_T21);
  ig51G25.def("fsp_H22", &minerals::ig51G25::fsp_H22);
  ig51G25.def("cpx_W24", &minerals::ig51G25::cpx_W24);
  ig51G25.def("opx_W24", &minerals::ig51G25::opx_W24);
  ig51G25.def("ilm_W24", &minerals::ig51G25::ilm_W24);
  ig51G25.def("bi_G25", &minerals::ig51G25::bi_G25);
  ig51G25.def("mu_W14", &minerals::ig51G25::mu_W14);
  ig51G25.def("amp_G16", &minerals::ig51G25::amp_G16);
  ig51G25.def("ep_H11", &minerals::ig51G25::ep_H11);
  ig51G25.def("cd_G25", &minerals::ig51G25::cd_G25);
  auto DKS_2013_solids = catalog.def_submodule("DKS_2013_solids");
  DKS_2013_solids.def("stishovite", &minerals::DKS_2013_solids::stishovite);
  DKS_2013_solids.def("perovskite", &minerals::DKS_2013_solids::perovskite);
  DKS_2013_solids.def("periclase", &minerals::DKS_2013_solids::periclase);
  auto DKS_2013_liquids = catalog.def_submodule("DKS_2013_liquids");
  DKS_2013_liquids.def("SiO2_liquid", &minerals::DKS_2013_liquids::SiO2_liquid);
  DKS_2013_liquids.def("MgSiO3_liquid",
                       &minerals::DKS_2013_liquids::MgSiO3_liquid);
  DKS_2013_liquids.def("MgSi2O5_liquid",
                       &minerals::DKS_2013_liquids::MgSi2O5_liquid);
  DKS_2013_liquids.def("MgSi3O7_liquid",
                       &minerals::DKS_2013_liquids::MgSi3O7_liquid);
  DKS_2013_liquids.def("MgSi5O11_liquid",
                       &minerals::DKS_2013_liquids::MgSi5O11_liquid);
  DKS_2013_liquids.def("Mg2SiO4_liquid",
                       &minerals::DKS_2013_liquids::Mg2SiO4_liquid);
  DKS_2013_liquids.def("Mg3Si2O7_liquid",
                       &minerals::DKS_2013_liquids::Mg3Si2O7_liquid);
  DKS_2013_liquids.def("Mg5SiO7_liquid",
                       &minerals::DKS_2013_liquids::Mg5SiO7_liquid);
  DKS_2013_liquids.def("MgO_liquid", &minerals::DKS_2013_liquids::MgO_liquid);
  auto SLB_2005 = catalog.def_submodule("SLB_2005");
  SLB_2005.def("stishovite", &minerals::SLB_2005::stishovite);
  SLB_2005.def("periclase", &minerals::SLB_2005::periclase);
  SLB_2005.def("wuestite", &minerals::SLB_2005::wuestite);
  SLB_2005.def("mg_perovskite", &minerals::SLB_2005::mg_perovskite);
  SLB_2005.def("fe_perovskite", &minerals::SLB_2005::fe_perovskite);
  SLB_2005.def("mg_bridgmanite", &minerals::SLB_2005::mg_bridgmanite);
  SLB_2005.def("fe_bridgmanite", &minerals::SLB_2005::fe_bridgmanite);
  auto SLB_2011_ZSB_2013 = catalog.def_submodule("SLB_2011_ZSB_2013");
  SLB_2011_ZSB_2013.def("stishovite", &minerals::SLB_2011_ZSB_2013::stishovite);
  SLB_2011_ZSB_2013.def("periclase", &minerals::SLB_2011_ZSB_2013::periclase);
  SLB_2011_ZSB_2013.def("wuestite", &minerals::SLB_2011_ZSB_2013::wuestite);
  SLB_2011_ZSB_2013.def("mg_perovskite",
                        &minerals::SLB_2011_ZSB_2013::mg_perovskite);
  SLB_2011_ZSB_2013.def("fe_perovskite",
                        &minerals::SLB_2011_ZSB_2013::fe_perovskite);
  SLB_2011_ZSB_2013.def("mg_bridgmanite",
                        &minerals::SLB_2011_ZSB_2013::mg_bridgmanite);
  SLB_2011_ZSB_2013.def("fe_bridgmanite",
                        &minerals::SLB_2011_ZSB_2013::fe_bridgmanite);
  auto SLB_2022 = catalog.def_submodule("SLB_2022");
  SLB_2022.attr("phase_aliases") = minerals::SLB_2022::phase_aliases();
  SLB_2022.def("ab", &minerals::SLB_2022::ab);
  SLB_2022.def("al", &minerals::SLB_2022::al);
  SLB_2022.def("alpv", &minerals::SLB_2022::alpv);
  SLB_2022.def("an", &minerals::SLB_2022::an);
  SLB_2022.def("anao", &minerals::SLB_2022::anao);
  SLB_2022.def("apbo", &minerals::SLB_2022::apbo);
  SLB_2022.def("appv", &minerals::SLB_2022::appv);
  SLB_2022.def("capv", &minerals::SLB_2022::capv);
  SLB_2022.def("cats", &minerals::SLB_2022::cats);
  SLB_2022.def("cen", &minerals::SLB_2022::cen);
  SLB_2022.def("co", &minerals::SLB_2022::co);
  SLB_2022.def("coes", &minerals::SLB_2022::coes);
  SLB_2022.def("crst", &minerals::SLB_2022::crst);
  SLB_2022.def("di", &minerals::SLB_2022::di);
  SLB_2022.def("en", &minerals::SLB_2022::en);
  SLB_2022.def("fa", &minerals::SLB_2022::fa);
  SLB_2022.def("fapv", &minerals::SLB_2022::fapv);
  SLB_2022.def("fec2", &minerals::SLB_2022::fec2);
  SLB_2022.def("fecf", &minerals::SLB_2022::fecf);
  SLB_2022.def("feil", &minerals::SLB_2022::feil);
  SLB_2022.def("fepv", &minerals::SLB_2022::fepv);
  SLB_2022.def("feri", &minerals::SLB_2022::feri);
  SLB_2022.def("fewa", &minerals::SLB_2022::fewa);
  SLB_2022.def("flpv", &minerals::SLB_2022::flpv);
  SLB_2022.def("fnal", &minerals::SLB_2022::fnal);
  SLB_2022.def("fo", &minerals::SLB_2022::fo);
  SLB_2022.def("fppv", &minerals::SLB_2022::fppv);
  SLB_2022.def("fs", &minerals::SLB_2022::fs);
  SLB_2022.def("gr", &minerals::SLB_2022::gr);
  SLB_2022.def("hc", &minerals::SLB_2022::hc);
  SLB_2022.def("he", &minerals::SLB_2022::he);
  SLB_2022.def("hem", &minerals::SLB_2022::hem);
  SLB_2022.def("hepv", &minerals::SLB_2022::hepv);
  SLB_2022.def("hlpv", &minerals::SLB_2022::hlpv);
  SLB_2022.def("hmag", &minerals::SLB_2022::hmag);
  SLB_2022.def("hppv", &minerals::SLB_2022::hppv);
  SLB_2022.def("jd", &minerals::SLB_2022::jd);
  SLB_2022.def("ky", &minerals::SLB_2022::ky);
  SLB_2022.def("lppv", &minerals::SLB_2022::lppv);
  SLB_2022.def("mag", &minerals::SLB_2022::mag);
  SLB_2022.def("mgc2", &minerals::SLB_2022::mgc2);
  SLB_2022.def("mgcf", &minerals::SLB_2022::mgcf);
  SLB_2022.def("mgil", &minerals::SLB_2022::mgil);
  SLB_2022.def("mgmj", &minerals::SLB_2022::mgmj);
  SLB_2022.def("mgpv", &minerals::SLB_2022::mgpv);
  SLB_2022.def("mgri", &minerals::SLB_2022::mgri);
  SLB_2022.def("mgts", &minerals::SLB_2022::mgts);
  SLB_2022.def("mgwa", &minerals::SLB_2022::mgwa);
  SLB_2022.def("mnal", &minerals::SLB_2022::mnal);
  SLB_2022.def("mppv", &minerals::SLB_2022::mppv);
  SLB_2022.def("nacf", &minerals::SLB_2022::nacf);
  SLB_2022.def("namj", &minerals::SLB_2022::namj);
  SLB_2022.def("neph", &minerals::SLB_2022::neph);
  SLB_2022.def("nnal", &minerals::SLB_2022::nnal);
  SLB_2022.def("odi", &minerals::SLB_2022::odi);
  SLB_2022.def("pe", &minerals::SLB_2022::pe);
  SLB_2022.def("py", &minerals::SLB_2022::py);
  SLB_2022.def("qtz", &minerals::SLB_2022::qtz);
  SLB_2022.def("sp", &minerals::SLB_2022::sp);
  SLB_2022.def("st", &minerals::SLB_2022::st);
  SLB_2022.def("wu", &minerals::SLB_2022::wu);
  SLB_2022.def("wuls", &minerals::SLB_2022::wuls);
  SLB_2022.def("c2c_pyroxene", &minerals::SLB_2022::c2c_pyroxene);
  SLB_2022.def("calcium_ferrite_structured_phase",
               &minerals::SLB_2022::calcium_ferrite_structured_phase);
  SLB_2022.def("clinopyroxene", &minerals::SLB_2022::clinopyroxene);
  SLB_2022.def("garnet", &minerals::SLB_2022::garnet);
  SLB_2022.def("ilmenite", &minerals::SLB_2022::ilmenite);
  SLB_2022.def("ferropericlase", &minerals::SLB_2022::ferropericlase);
  SLB_2022.def("new_aluminous_phase", &minerals::SLB_2022::new_aluminous_phase);
  SLB_2022.def("olivine", &minerals::SLB_2022::olivine);
  SLB_2022.def("orthopyroxene", &minerals::SLB_2022::orthopyroxene);
  SLB_2022.def("plagioclase", &minerals::SLB_2022::plagioclase);
  SLB_2022.def("post_perovskite", &minerals::SLB_2022::post_perovskite);
  SLB_2022.def("bridgmanite", &minerals::SLB_2022::bridgmanite);
  SLB_2022.def("ringwoodite", &minerals::SLB_2022::ringwoodite);
  SLB_2022.def("mg_fe_aluminous_spinel",
               &minerals::SLB_2022::mg_fe_aluminous_spinel);
  SLB_2022.def("wadsleyite", &minerals::SLB_2022::wadsleyite);
  SLB_2022.def("albite", &minerals::SLB_2022::albite);
  SLB_2022.def("almandine", &minerals::SLB_2022::almandine);
  SLB_2022.def("al_perovskite", &minerals::SLB_2022::al_perovskite);
  SLB_2022.def("anorthite", &minerals::SLB_2022::anorthite);
  SLB_2022.def("alpha_nao2_phase", &minerals::SLB_2022::alpha_nao2_phase);
  SLB_2022.def("alpha_pbo_2_sio_2", &minerals::SLB_2022::alpha_pbo_2_sio_2);
  SLB_2022.def("al_post_perovskite", &minerals::SLB_2022::al_post_perovskite);
  SLB_2022.def("ca_perovskite", &minerals::SLB_2022::ca_perovskite);
  SLB_2022.def("lime_tschermak", &minerals::SLB_2022::lime_tschermak);
  SLB_2022.def("clinoenstatite", &minerals::SLB_2022::clinoenstatite);
  SLB_2022.def("corundum", &minerals::SLB_2022::corundum);
  SLB_2022.def("coesite", &minerals::SLB_2022::coesite);
  SLB_2022.def("cristobalite", &minerals::SLB_2022::cristobalite);
  SLB_2022.def("diopside", &minerals::SLB_2022::diopside);
  SLB_2022.def("enstatite", &minerals::SLB_2022::enstatite);
  SLB_2022.def("fayalite", &minerals::SLB_2022::fayalite);
  SLB_2022.def("fealo3_perovskite_hs",
               &minerals::SLB_2022::fealo3_perovskite_hs);
  SLB_2022.def("hp_clinoferrosilite", &minerals::SLB_2022::hp_clinoferrosilite);
  SLB_2022.def("fe_ca_ferrite", &minerals::SLB_2022::fe_ca_ferrite);
  SLB_2022.def("fe_akimotoite", &minerals::SLB_2022::fe_akimotoite);
  SLB_2022.def("fe_perovskite", &minerals::SLB_2022::fe_perovskite);
  SLB_2022.def("fe_ringwoodite", &minerals::SLB_2022::fe_ringwoodite);
  SLB_2022.def("fe_wadsleyite", &minerals::SLB_2022::fe_wadsleyite);
  SLB_2022.def("fe_perovskite_low_spin",
               &minerals::SLB_2022::fe_perovskite_low_spin);
  SLB_2022.def("fe_nal_phase", &minerals::SLB_2022::fe_nal_phase);
  SLB_2022.def("forsterite", &minerals::SLB_2022::forsterite);
  SLB_2022.def("fe_postperovskite", &minerals::SLB_2022::fe_postperovskite);
  SLB_2022.def("ferrosilite", &minerals::SLB_2022::ferrosilite);
  SLB_2022.def("grossular", &minerals::SLB_2022::grossular);
  SLB_2022.def("hercynite", &minerals::SLB_2022::hercynite);
  SLB_2022.def("hedenbergite", &minerals::SLB_2022::hedenbergite);
  SLB_2022.def("hematite", &minerals::SLB_2022::hematite);
  SLB_2022.def("fe2o3_perovskite_hs", &minerals::SLB_2022::fe2o3_perovskite_hs);
  SLB_2022.def("fe2o3_perovskite_ls", &minerals::SLB_2022::fe2o3_perovskite_ls);
  SLB_2022.def("high_pressure_magnetit",
               &minerals::SLB_2022::high_pressure_magnetit);
  SLB_2022.def("hs_fe2o3_post_perovski",
               &minerals::SLB_2022::hs_fe2o3_post_perovski);
  SLB_2022.def("jadeite", &minerals::SLB_2022::jadeite);
  SLB_2022.def("kyanite", &minerals::SLB_2022::kyanite);
  SLB_2022.def("ls_fe2o3_post_perovski",
               &minerals::SLB_2022::ls_fe2o3_post_perovski);
  SLB_2022.def("magnetite", &minerals::SLB_2022::magnetite);
  SLB_2022.def("hp_clinoenstatite", &minerals::SLB_2022::hp_clinoenstatite);
  SLB_2022.def("mg_ca_ferrite", &minerals::SLB_2022::mg_ca_ferrite);
  SLB_2022.def("mg_akimotoite", &minerals::SLB_2022::mg_akimotoite);
  SLB_2022.def("mg_majorite", &minerals::SLB_2022::mg_majorite);
  SLB_2022.def("mg_perovskite", &minerals::SLB_2022::mg_perovskite);
  SLB_2022.def("mg_ringwoodite", &minerals::SLB_2022::mg_ringwoodite);
  SLB_2022.def("mg_tschermaks", &minerals::SLB_2022::mg_tschermaks);
  SLB_2022.def("mg_wadsleyite", &minerals::SLB_2022::mg_wadsleyite);
  SLB_2022.def("mg_nal_phase", &minerals::SLB_2022::mg_nal_phase);
  SLB_2022.def("mg_postperovskite", &minerals::SLB_2022::mg_postperovskite);
  SLB_2022.def("na_ca_ferrite", &minerals::SLB_2022::na_ca_ferrite);
  SLB_2022.def("na_majorite", &minerals::SLB_2022::na_majorite);
  SLB_2022.def("nepheline", &minerals::SLB_2022::nepheline);
  SLB_2022.def("na_nal_phase", &minerals::SLB_2022::na_nal_phase);
  SLB_2022.def("ortho_diopside", &minerals::SLB_2022::ortho_diopside);
  SLB_2022.def("periclase", &minerals::SLB_2022::periclase);
  SLB_2022.def("pyrope", &minerals::SLB_2022::pyrope);
  SLB_2022.def("quartz", &minerals::SLB_2022::quartz);
  SLB_2022.def("spinel", &minerals::SLB_2022::spinel);
  SLB_2022.def("stishovite", &minerals::SLB_2022::stishovite);
  SLB_2022.def("wustite", &minerals::SLB_2022::wustite);
  SLB_2022.def("wustite_low_spin", &minerals::SLB_2022::wustite_low_spin);
  SLB_2022.def("c2c", &minerals::SLB_2022::c2c);
  SLB_2022.def("cf", &minerals::SLB_2022::cf);
  SLB_2022.def("cpx", &minerals::SLB_2022::cpx);
  SLB_2022.def("gt", &minerals::SLB_2022::gt);
  SLB_2022.def("il", &minerals::SLB_2022::il);
  SLB_2022.def("mw", &minerals::SLB_2022::mw);
  SLB_2022.def("nal", &minerals::SLB_2022::nal);
  SLB_2022.def("ol", &minerals::SLB_2022::ol);
  SLB_2022.def("opx", &minerals::SLB_2022::opx);
  SLB_2022.def("plg", &minerals::SLB_2022::plg);
  SLB_2022.def("ppv", &minerals::SLB_2022::ppv);
  SLB_2022.def("pv", &minerals::SLB_2022::pv);
  SLB_2022.def("ri", &minerals::SLB_2022::ri);
  SLB_2022.def("wa", &minerals::SLB_2022::wa);
  auto HHPH_2013 = catalog.def_submodule("HHPH_2013");
  HHPH_2013.def("fo", &minerals::HHPH_2013::fo);
  HHPH_2013.def("fa", &minerals::HHPH_2013::fa);
  HHPH_2013.def("mwd", &minerals::HHPH_2013::mwd);
  HHPH_2013.def("fwd", &minerals::HHPH_2013::fwd);
  HHPH_2013.def("mrw", &minerals::HHPH_2013::mrw);
  HHPH_2013.def("frw", &minerals::HHPH_2013::frw);
  HHPH_2013.def("mpv", &minerals::HHPH_2013::mpv);
  HHPH_2013.def("fpv", &minerals::HHPH_2013::fpv);
  HHPH_2013.def("apv", &minerals::HHPH_2013::apv);
  HHPH_2013.def("npv", &minerals::HHPH_2013::npv);
  HHPH_2013.def("cpv", &minerals::HHPH_2013::cpv);
  HHPH_2013.def("mak", &minerals::HHPH_2013::mak);
  HHPH_2013.def("fak", &minerals::HHPH_2013::fak);
  HHPH_2013.def("maj", &minerals::HHPH_2013::maj);
  HHPH_2013.def("nagt", &minerals::HHPH_2013::nagt);
  HHPH_2013.def("py", &minerals::HHPH_2013::py);
  HHPH_2013.def("alm", &minerals::HHPH_2013::alm);
  HHPH_2013.def("gr", &minerals::HHPH_2013::gr);
  HHPH_2013.def("en", &minerals::HHPH_2013::en);
  HHPH_2013.def("cen", &minerals::HHPH_2013::cen);
  HHPH_2013.def("hen", &minerals::HHPH_2013::hen);
  HHPH_2013.def("hfs", &minerals::HHPH_2013::hfs);
  HHPH_2013.def("fs", &minerals::HHPH_2013::fs);
  HHPH_2013.def("mgts", &minerals::HHPH_2013::mgts);
  HHPH_2013.def("di", &minerals::HHPH_2013::di);
  HHPH_2013.def("hed", &minerals::HHPH_2013::hed);
  HHPH_2013.def("jd", &minerals::HHPH_2013::jd);
  HHPH_2013.def("cats", &minerals::HHPH_2013::cats);
  HHPH_2013.def("stv", &minerals::HHPH_2013::stv);
  HHPH_2013.def("macf", &minerals::HHPH_2013::macf);
  HHPH_2013.def("mscf", &minerals::HHPH_2013::mscf);
  HHPH_2013.def("fscf", &minerals::HHPH_2013::fscf);
  HHPH_2013.def("nacf", &minerals::HHPH_2013::nacf);
  HHPH_2013.def("cacf", &minerals::HHPH_2013::cacf);
  HHPH_2013.def("manal", &minerals::HHPH_2013::manal);
  HHPH_2013.def("nanal", &minerals::HHPH_2013::nanal);
  HHPH_2013.def("msnal", &minerals::HHPH_2013::msnal);
  HHPH_2013.def("fsnal", &minerals::HHPH_2013::fsnal);
  HHPH_2013.def("canal", &minerals::HHPH_2013::canal);
  HHPH_2013.def("per", &minerals::HHPH_2013::per);
  HHPH_2013.def("fper", &minerals::HHPH_2013::fper);
  HHPH_2013.def("cor", &minerals::HHPH_2013::cor);
  HHPH_2013.def("mcor", &minerals::HHPH_2013::mcor);
  HHPH_2013.def("coe", &minerals::HHPH_2013::coe);
  HHPH_2013.def("gfm", &minerals::HHPH_2013::gfm);
  HHPH_2013.def("fpvm", &minerals::HHPH_2013::fpvm);
  HHPH_2013.def("cpvm", &minerals::HHPH_2013::cpvm);
  HHPH_2013.def("npvm", &minerals::HHPH_2013::npvm);
  HHPH_2013.def("mpvm", &minerals::HHPH_2013::mpvm);
  HHPH_2013.def("fpvm_cpv", &minerals::HHPH_2013::fpvm_cpv);
  HHPH_2013.def("apvm", &minerals::HHPH_2013::apvm);
  HHPH_2013.def("npvm_cpv", &minerals::HHPH_2013::npvm_cpv);
  HHPH_2013.def("fcor", &minerals::HHPH_2013::fcor);
  HHPH_2013.def("oscf", &minerals::HHPH_2013::oscf);
  HHPH_2013.def("nacfm", &minerals::HHPH_2013::nacfm);
  HHPH_2013.def("o1nal", &minerals::HHPH_2013::o1nal);
  HHPH_2013.def("o2nal", &minerals::HHPH_2013::o2nal);
  HHPH_2013.def("aak", &minerals::HHPH_2013::aak);
  HHPH_2013.def("cfs", &minerals::HHPH_2013::cfs);
  HHPH_2013.def("cen_cpx", &minerals::HHPH_2013::cen_cpx);
  HHPH_2013.def("cfm", &minerals::HHPH_2013::cfm);
  HHPH_2013.def("fm", &minerals::HHPH_2013::fm);
  HHPH_2013.def("odi", &minerals::HHPH_2013::odi);
  HHPH_2013.def("en_hpx", &minerals::HHPH_2013::en_hpx);
  HHPH_2013.def("fs_hpx", &minerals::HHPH_2013::fs_hpx);
  HHPH_2013.def("fm_hpx", &minerals::HHPH_2013::fm_hpx);
  HHPH_2013.def("hmts", &minerals::HHPH_2013::hmts);
  HHPH_2013.def("g", &minerals::HHPH_2013::g);
  HHPH_2013.def("fp", &minerals::HHPH_2013::fp);
  HHPH_2013.def("mpv_solution", &minerals::HHPH_2013::mpv_solution);
  HHPH_2013.def("cpv_solution", &minerals::HHPH_2013::cpv_solution);
  HHPH_2013.def("cor_solution", &minerals::HHPH_2013::cor_solution);
  HHPH_2013.def("cf", &minerals::HHPH_2013::cf);
  HHPH_2013.def("nal", &minerals::HHPH_2013::nal);
  HHPH_2013.def("aki", &minerals::HHPH_2013::aki);
  HHPH_2013.def("ol", &minerals::HHPH_2013::ol);
  HHPH_2013.def("wad", &minerals::HHPH_2013::wad);
  HHPH_2013.def("ring", &minerals::HHPH_2013::ring);
  HHPH_2013.def("cpx", &minerals::HHPH_2013::cpx);
  HHPH_2013.def("opx", &minerals::HHPH_2013::opx);
  HHPH_2013.def("hpx", &minerals::HHPH_2013::hpx);
  HHPH_2013.def(
      "cov", []() { return covariance_dict(minerals::HHPH_2013::cov()); },
      "Return endmember zero-point energy covariances in (J/mol)². The "
      "endmember_names list gives the row and column ordering. Each call "
      "returns independent data.");
  auto HP_2011_fluids = catalog.def_submodule("HP_2011_fluids");
  HP_2011_fluids.def("H2O", &minerals::HP_2011_fluids::H2O);
  HP_2011_fluids.def("CO2", &minerals::HP_2011_fluids::CO2);
  HP_2011_fluids.def("CH4", &minerals::HP_2011_fluids::CH4);
  HP_2011_fluids.def("O2", &minerals::HP_2011_fluids::O2);
  HP_2011_fluids.def("H2", &minerals::HP_2011_fluids::H2);
  HP_2011_fluids.def("S2", &minerals::HP_2011_fluids::S2);
  HP_2011_fluids.def("H2S", &minerals::HP_2011_fluids::H2S);
  auto ig50NCKFMASTOCr = catalog.def_submodule("ig50NCKFMASTOCr");
  ig50NCKFMASTOCr.def("cats_nood", &minerals::ig50NCKFMASTOCr::cats_nood);
  ig50NCKFMASTOCr.def("hem_nood", &minerals::ig50NCKFMASTOCr::hem_nood);
  ig50NCKFMASTOCr.def("herc_nood", &minerals::ig50NCKFMASTOCr::herc_nood);
  ig50NCKFMASTOCr.def("ilm_nood", &minerals::ig50NCKFMASTOCr::ilm_nood);
  ig50NCKFMASTOCr.def("sp_nood", &minerals::ig50NCKFMASTOCr::sp_nood);
  ig50NCKFMASTOCr.def("abhI", &minerals::ig50NCKFMASTOCr::abhI);
  ig50NCKFMASTOCr.def("anC", &minerals::ig50NCKFMASTOCr::anC);
  ig50NCKFMASTOCr.def("cfm", &minerals::ig50NCKFMASTOCr::cfm);
  ig50NCKFMASTOCr.def("knom", &minerals::ig50NCKFMASTOCr::knom);
  ig50NCKFMASTOCr.def("tig", &minerals::ig50NCKFMASTOCr::tig);
  ig50NCKFMASTOCr.def("fm", &minerals::ig50NCKFMASTOCr::fm);
  ig50NCKFMASTOCr.def("odi", &minerals::ig50NCKFMASTOCr::odi);
  ig50NCKFMASTOCr.def("cren", &minerals::ig50NCKFMASTOCr::cren);
  ig50NCKFMASTOCr.def("obuf", &minerals::ig50NCKFMASTOCr::obuf);
  ig50NCKFMASTOCr.def("mess", &minerals::ig50NCKFMASTOCr::mess);
  ig50NCKFMASTOCr.def("ojd", &minerals::ig50NCKFMASTOCr::ojd);
  ig50NCKFMASTOCr.def("cfs", &minerals::ig50NCKFMASTOCr::cfs);
  ig50NCKFMASTOCr.def("crdi", &minerals::ig50NCKFMASTOCr::crdi);
  ig50NCKFMASTOCr.def("cess", &minerals::ig50NCKFMASTOCr::cess);
  ig50NCKFMASTOCr.def("cbuf", &minerals::ig50NCKFMASTOCr::cbuf);
  ig50NCKFMASTOCr.def("cen", &minerals::ig50NCKFMASTOCr::cen);
  ig50NCKFMASTOCr.def("cfm_cpx", &minerals::ig50NCKFMASTOCr::cfm_cpx);
  ig50NCKFMASTOCr.def("kjd", &minerals::ig50NCKFMASTOCr::kjd);
  ig50NCKFMASTOCr.def("nsp", &minerals::ig50NCKFMASTOCr::nsp);
  ig50NCKFMASTOCr.def("isp", &minerals::ig50NCKFMASTOCr::isp);
  ig50NCKFMASTOCr.def("nhc", &minerals::ig50NCKFMASTOCr::nhc);
  ig50NCKFMASTOCr.def("ihc", &minerals::ig50NCKFMASTOCr::ihc);
  ig50NCKFMASTOCr.def("nmt", &minerals::ig50NCKFMASTOCr::nmt);
  ig50NCKFMASTOCr.def("imt", &minerals::ig50NCKFMASTOCr::imt);
  ig50NCKFMASTOCr.def("pcr", &minerals::ig50NCKFMASTOCr::pcr);
  ig50NCKFMASTOCr.def("qndm", &minerals::ig50NCKFMASTOCr::qndm);
  ig50NCKFMASTOCr.def("oilm", &minerals::ig50NCKFMASTOCr::oilm);
  ig50NCKFMASTOCr.def("dilm", &minerals::ig50NCKFMASTOCr::dilm);
  ig50NCKFMASTOCr.def("dhem", &minerals::ig50NCKFMASTOCr::dhem);
  ig50NCKFMASTOCr.def("pl4tr", &minerals::ig50NCKFMASTOCr::pl4tr);
  ig50NCKFMASTOCr.def("k4tr", &minerals::ig50NCKFMASTOCr::k4tr);
  ig50NCKFMASTOCr.def("pli", &minerals::ig50NCKFMASTOCr::pli);
  ig50NCKFMASTOCr.def("plc", &minerals::ig50NCKFMASTOCr::plc);
  ig50NCKFMASTOCr.def("ol", &minerals::ig50NCKFMASTOCr::ol);
  ig50NCKFMASTOCr.def("ksp", &minerals::ig50NCKFMASTOCr::ksp);
  ig50NCKFMASTOCr.def("g", &minerals::ig50NCKFMASTOCr::g);
  ig50NCKFMASTOCr.def("opx", &minerals::ig50NCKFMASTOCr::opx);
  ig50NCKFMASTOCr.def("cpx", &minerals::ig50NCKFMASTOCr::cpx);
  ig50NCKFMASTOCr.def("spn", &minerals::ig50NCKFMASTOCr::spn);
  ig50NCKFMASTOCr.def("ilm", &minerals::ig50NCKFMASTOCr::ilm);
  auto mp50KFMASH = catalog.def_submodule("mp50KFMASH");
  mp50KFMASH.def("q4L", &minerals::mp50KFMASH::q4L);
  mp50KFMASH.def("slL", &minerals::mp50KFMASH::slL);
  mp50KFMASH.def("fo2L", &minerals::mp50KFMASH::fo2L);
  mp50KFMASH.def("fa2L", &minerals::mp50KFMASH::fa2L);
  mp50KFMASH.def("annm", &minerals::mp50KFMASH::annm);
  mp50KFMASH.def("obi", &minerals::mp50KFMASH::obi);
  mp50KFMASH.def("fm", &minerals::mp50KFMASH::fm);
  mp50KFMASH.def("fspm", &minerals::mp50KFMASH::fspm);
  mp50KFMASH.def("spro", &minerals::mp50KFMASH::spro);
  mp50KFMASH.def("mstm", &minerals::mp50KFMASH::mstm);
  mp50KFMASH.def("ochl1", &minerals::mp50KFMASH::ochl1);
  mp50KFMASH.def("ochl4", &minerals::mp50KFMASH::ochl4);
  mp50KFMASH.def("g", &minerals::mp50KFMASH::g);
  mp50KFMASH.def("liq", &minerals::mp50KFMASH::liq);
  mp50KFMASH.def("mu", &minerals::mp50KFMASH::mu);
  mp50KFMASH.def("bi", &minerals::mp50KFMASH::bi);
  mp50KFMASH.def("opx", &minerals::mp50KFMASH::opx);
  mp50KFMASH.def("sa", &minerals::mp50KFMASH::sa);
  mp50KFMASH.def("cd", &minerals::mp50KFMASH::cd);
  mp50KFMASH.def("st", &minerals::mp50KFMASH::st);
  mp50KFMASH.def("chl", &minerals::mp50KFMASH::chl);
  mp50KFMASH.def("ctd", &minerals::mp50KFMASH::ctd);
  mp50KFMASH.def("sp1", &minerals::mp50KFMASH::sp1);
  auto mp50MnNCKFMASHTO = catalog.def_submodule("mp50MnNCKFMASHTO");
  mp50MnNCKFMASHTO.def("hem_nood", &minerals::mp50MnNCKFMASHTO::hem_nood);
  mp50MnNCKFMASHTO.def("ilm_nood", &minerals::mp50MnNCKFMASHTO::ilm_nood);
  mp50MnNCKFMASHTO.def("mt_nood", &minerals::mp50MnNCKFMASHTO::mt_nood);
  mp50MnNCKFMASHTO.def("kho", &minerals::mp50MnNCKFMASHTO::kho);
  mp50MnNCKFMASHTO.def("q4L", &minerals::mp50MnNCKFMASHTO::q4L);
  mp50MnNCKFMASHTO.def("slL", &minerals::mp50MnNCKFMASHTO::slL);
  mp50MnNCKFMASHTO.def("fo2L", &minerals::mp50MnNCKFMASHTO::fo2L);
  mp50MnNCKFMASHTO.def("fa2L", &minerals::mp50MnNCKFMASHTO::fa2L);
  mp50MnNCKFMASHTO.def("anC", &minerals::mp50MnNCKFMASHTO::anC);
  mp50MnNCKFMASHTO.def("mut", &minerals::mp50MnNCKFMASHTO::mut);
  mp50MnNCKFMASHTO.def("celt", &minerals::mp50MnNCKFMASHTO::celt);
  mp50MnNCKFMASHTO.def("fcelt", &minerals::mp50MnNCKFMASHTO::fcelt);
  mp50MnNCKFMASHTO.def("pat", &minerals::mp50MnNCKFMASHTO::pat);
  mp50MnNCKFMASHTO.def("fmu", &minerals::mp50MnNCKFMASHTO::fmu);
  mp50MnNCKFMASHTO.def("mat", &minerals::mp50MnNCKFMASHTO::mat);
  mp50MnNCKFMASHTO.def("annm", &minerals::mp50MnNCKFMASHTO::annm);
  mp50MnNCKFMASHTO.def("obi", &minerals::mp50MnNCKFMASHTO::obi);
  mp50MnNCKFMASHTO.def("tbi", &minerals::mp50MnNCKFMASHTO::tbi);
  mp50MnNCKFMASHTO.def("fbi", &minerals::mp50MnNCKFMASHTO::fbi);
  mp50MnNCKFMASHTO.def("mmbi", &minerals::mp50MnNCKFMASHTO::mmbi);
  mp50MnNCKFMASHTO.def("fm", &minerals::mp50MnNCKFMASHTO::fm);
  mp50MnNCKFMASHTO.def("fopx", &minerals::mp50MnNCKFMASHTO::fopx);
  mp50MnNCKFMASHTO.def("mnopx", &minerals::mp50MnNCKFMASHTO::mnopx);
  mp50MnNCKFMASHTO.def("odi", &minerals::mp50MnNCKFMASHTO::odi);
  mp50MnNCKFMASHTO.def("fspm", &minerals::mp50MnNCKFMASHTO::fspm);
  mp50MnNCKFMASHTO.def("spro", &minerals::mp50MnNCKFMASHTO::spro);
  mp50MnNCKFMASHTO.def("ospr", &minerals::mp50MnNCKFMASHTO::ospr);
  mp50MnNCKFMASHTO.def("mncd", &minerals::mp50MnNCKFMASHTO::mncd);
  mp50MnNCKFMASHTO.def("mstm", &minerals::mp50MnNCKFMASHTO::mstm);
  mp50MnNCKFMASHTO.def("mnstm", &minerals::mp50MnNCKFMASHTO::mnstm);
  mp50MnNCKFMASHTO.def("msto", &minerals::mp50MnNCKFMASHTO::msto);
  mp50MnNCKFMASHTO.def("mstt", &minerals::mp50MnNCKFMASHTO::mstt);
  mp50MnNCKFMASHTO.def("ochl1", &minerals::mp50MnNCKFMASHTO::ochl1);
  mp50MnNCKFMASHTO.def("ochl4", &minerals::mp50MnNCKFMASHTO::ochl4);
  mp50MnNCKFMASHTO.def("f3clin", &minerals::mp50MnNCKFMASHTO::f3clin);
  mp50MnNCKFMASHTO.def("mmchl", &minerals::mp50MnNCKFMASHTO::mmchl);
  mp50MnNCKFMASHTO.def("mnct", &minerals::mp50MnNCKFMASHTO::mnct);
  mp50MnNCKFMASHTO.def("ctdo", &minerals::mp50MnNCKFMASHTO::ctdo);
  mp50MnNCKFMASHTO.def("oilm", &minerals::mp50MnNCKFMASHTO::oilm);
  mp50MnNCKFMASHTO.def("dilm", &minerals::mp50MnNCKFMASHTO::dilm);
  mp50MnNCKFMASHTO.def("dhem", &minerals::mp50MnNCKFMASHTO::dhem);
  mp50MnNCKFMASHTO.def("imt", &minerals::mp50MnNCKFMASHTO::imt);
  mp50MnNCKFMASHTO.def("dmt", &minerals::mp50MnNCKFMASHTO::dmt);
  mp50MnNCKFMASHTO.def("g", &minerals::mp50MnNCKFMASHTO::g);
  mp50MnNCKFMASHTO.def("liq", &minerals::mp50MnNCKFMASHTO::liq);
  mp50MnNCKFMASHTO.def("pl4tr", &minerals::mp50MnNCKFMASHTO::pl4tr);
  mp50MnNCKFMASHTO.def("k4tr", &minerals::mp50MnNCKFMASHTO::k4tr);
  mp50MnNCKFMASHTO.def("plc", &minerals::mp50MnNCKFMASHTO::plc);
  mp50MnNCKFMASHTO.def("ksp", &minerals::mp50MnNCKFMASHTO::ksp);
  mp50MnNCKFMASHTO.def("ep", &minerals::mp50MnNCKFMASHTO::ep);
  mp50MnNCKFMASHTO.def("ma", &minerals::mp50MnNCKFMASHTO::ma);
  mp50MnNCKFMASHTO.def("mu", &minerals::mp50MnNCKFMASHTO::mu);
  mp50MnNCKFMASHTO.def("bi", &minerals::mp50MnNCKFMASHTO::bi);
  mp50MnNCKFMASHTO.def("opx", &minerals::mp50MnNCKFMASHTO::opx);
  mp50MnNCKFMASHTO.def("sa", &minerals::mp50MnNCKFMASHTO::sa);
  mp50MnNCKFMASHTO.def("cd", &minerals::mp50MnNCKFMASHTO::cd);
  mp50MnNCKFMASHTO.def("st", &minerals::mp50MnNCKFMASHTO::st);
  mp50MnNCKFMASHTO.def("chl", &minerals::mp50MnNCKFMASHTO::chl);
  mp50MnNCKFMASHTO.def("ctd", &minerals::mp50MnNCKFMASHTO::ctd);
  mp50MnNCKFMASHTO.def("sp", &minerals::mp50MnNCKFMASHTO::sp);
  mp50MnNCKFMASHTO.def("ilmm", &minerals::mp50MnNCKFMASHTO::ilmm);
  mp50MnNCKFMASHTO.def("ilm", &minerals::mp50MnNCKFMASHTO::ilm);
  mp50MnNCKFMASHTO.def("mt1", &minerals::mp50MnNCKFMASHTO::mt1);
  auto ICL_2018 = catalog.def_submodule("ICL_2018");
  ICL_2018.def("EPOC_vinet", &minerals::ICL_2018::EPOC_vinet);
  ICL_2018.def("EPOC_bm", &minerals::ICL_2018::EPOC_bm);
  auto KMFBZ_2017 = catalog.def_submodule("KMFBZ_2017");
  KMFBZ_2017.def("bridgmanite", &minerals::KMFBZ_2017::bridgmanite);
  KMFBZ_2017.def("ferropericlase", &minerals::KMFBZ_2017::ferropericlase);
  KMFBZ_2017.def("mg_si_perovskite", &minerals::KMFBZ_2017::mg_si_perovskite);
  KMFBZ_2017.def("fe_si_perovskite", &minerals::KMFBZ_2017::fe_si_perovskite);
  KMFBZ_2017.def("fe_al_perovskite", &minerals::KMFBZ_2017::fe_al_perovskite);
  KMFBZ_2017.def("al_al_perovskite", &minerals::KMFBZ_2017::al_al_perovskite);
  KMFBZ_2017.def("periclase", &minerals::KMFBZ_2017::periclase);
  KMFBZ_2017.def("wuestite", &minerals::KMFBZ_2017::wuestite);
  KMFBZ_2017.def("ca_perovskite", &minerals::KMFBZ_2017::ca_perovskite);
  KMFBZ_2017.def("hcp_iron", &minerals::KMFBZ_2017::hcp_iron);
  KMFBZ_2017.def("perovskite", &minerals::KMFBZ_2017::perovskite);
  auto Matas_etal_2007 = catalog.def_submodule("Matas_etal_2007");
  Matas_etal_2007.def("mg_perovskite",
                      &minerals::Matas_etal_2007::mg_perovskite);
  Matas_etal_2007.def("fe_perovskite",
                      &minerals::Matas_etal_2007::fe_perovskite);
  Matas_etal_2007.def("al_perovskite",
                      &minerals::Matas_etal_2007::al_perovskite);
  Matas_etal_2007.def("ca_perovskite",
                      &minerals::Matas_etal_2007::ca_perovskite);
  Matas_etal_2007.def("periclase", &minerals::Matas_etal_2007::periclase);
  Matas_etal_2007.def("wuestite", &minerals::Matas_etal_2007::wuestite);
  Matas_etal_2007.def("ca_bridgmanite",
                      &minerals::Matas_etal_2007::ca_bridgmanite);
  Matas_etal_2007.def("mg_bridgmanite",
                      &minerals::Matas_etal_2007::mg_bridgmanite);
  Matas_etal_2007.def("fe_bridgmanite",
                      &minerals::Matas_etal_2007::fe_bridgmanite);
  Matas_etal_2007.def("al_bridgmanite",
                      &minerals::Matas_etal_2007::al_bridgmanite);
  auto Murakami_2013 = catalog.def_submodule("Murakami_2013");
  Murakami_2013.def("periclase", &minerals::Murakami_2013::periclase);
  Murakami_2013.def("wuestite", &minerals::Murakami_2013::wuestite);
  Murakami_2013.def("mg_perovskite", &minerals::Murakami_2013::mg_perovskite);
  Murakami_2013.def("fe_perovskite", &minerals::Murakami_2013::fe_perovskite);
  Murakami_2013.def("mg_bridgmanite", &minerals::Murakami_2013::mg_bridgmanite);
  Murakami_2013.def("fe_bridgmanite", &minerals::Murakami_2013::fe_bridgmanite);
  auto Murakami_etal_2012 = catalog.def_submodule("Murakami_etal_2012");
  Murakami_etal_2012.def("mg_perovskite",
                         &minerals::Murakami_etal_2012::mg_perovskite);
  Murakami_etal_2012.def("mg_perovskite_3rdorder",
                         &minerals::Murakami_etal_2012::mg_perovskite_3rdorder);
  Murakami_etal_2012.def("fe_perovskite",
                         &minerals::Murakami_etal_2012::fe_perovskite);
  Murakami_etal_2012.def("mg_periclase",
                         &minerals::Murakami_etal_2012::mg_periclase);
  Murakami_etal_2012.def("fe_periclase_HS",
                         &minerals::Murakami_etal_2012::fe_periclase_HS);
  Murakami_etal_2012.def("fe_periclase_LS",
                         &minerals::Murakami_etal_2012::fe_periclase_LS);
  Murakami_etal_2012.def("fe_periclase_HS_3rd",
                         &minerals::Murakami_etal_2012::fe_periclase_HS_3rd);
  Murakami_etal_2012.def("fe_periclase_LS_3rd",
                         &minerals::Murakami_etal_2012::fe_periclase_LS_3rd);
  Murakami_etal_2012.def("mg_bridgmanite",
                         &minerals::Murakami_etal_2012::mg_bridgmanite);
  Murakami_etal_2012.def("fe_bridgmanite",
                         &minerals::Murakami_etal_2012::fe_bridgmanite);
  Murakami_etal_2012.def(
      "mg_bridgmanite_3rdorder",
      &minerals::Murakami_etal_2012::mg_bridgmanite_3rdorder);
  auto RS_2014_liquids = catalog.def_submodule("RS_2014_liquids");
  RS_2014_liquids.def("Fe2SiO4_liquid",
                      &minerals::RS_2014_liquids::Fe2SiO4_liquid);
  auto Sundman_1991 = catalog.def_submodule("Sundman_1991");
  Sundman_1991.def("bcc_iron", &minerals::Sundman_1991::bcc_iron);
  Sundman_1991.def("fcc_iron", &minerals::Sundman_1991::fcc_iron);
  auto other = catalog.def_submodule("other");
  other.def("ZSB_2013_mg_perovskite", &minerals::other::ZSB_2013_mg_perovskite);
  other.def("ZSB_2013_fe_perovskite", &minerals::other::ZSB_2013_fe_perovskite);
  other.def("Speziale_fe_periclase_HS",
            &minerals::other::Speziale_fe_periclase_HS);
  other.def("Speziale_fe_periclase_LS",
            &minerals::other::Speziale_fe_periclase_LS);
  other.def("Liquid_Fe_Anderson", &minerals::other::Liquid_Fe_Anderson);
  other.def("Fe_Dewaele", &minerals::other::Fe_Dewaele);
  other.def("liquid_iron", &minerals::other::liquid_iron,
            "AA1994 liquid Fe with the Figure 5 heat capacity and unfitted "
            "S_0=100 J/(mol K).");
  auto SLB_2022_nonnegative_endmembers = catalog.def_submodule(
      "SLB_2022_nonnegative_endmembers",
      "SLB models with nonnegative endmember amounts in equilibrium.");
  SLB_2022_nonnegative_endmembers.attr("phase_aliases") =
      minerals::SLB_2022::phase_aliases();
  SLB_2022_nonnegative_endmembers.def(
      "ab", &minerals::SLB_2022_nonnegative_endmembers::ab);
  SLB_2022_nonnegative_endmembers.def(
      "al", &minerals::SLB_2022_nonnegative_endmembers::al);
  SLB_2022_nonnegative_endmembers.def(
      "alpv", &minerals::SLB_2022_nonnegative_endmembers::alpv);
  SLB_2022_nonnegative_endmembers.def(
      "an", &minerals::SLB_2022_nonnegative_endmembers::an);
  SLB_2022_nonnegative_endmembers.def(
      "anao", &minerals::SLB_2022_nonnegative_endmembers::anao);
  SLB_2022_nonnegative_endmembers.def(
      "apbo", &minerals::SLB_2022_nonnegative_endmembers::apbo);
  SLB_2022_nonnegative_endmembers.def(
      "appv", &minerals::SLB_2022_nonnegative_endmembers::appv);
  SLB_2022_nonnegative_endmembers.def(
      "capv", &minerals::SLB_2022_nonnegative_endmembers::capv);
  SLB_2022_nonnegative_endmembers.def(
      "cats", &minerals::SLB_2022_nonnegative_endmembers::cats);
  SLB_2022_nonnegative_endmembers.def(
      "cen", &minerals::SLB_2022_nonnegative_endmembers::cen);
  SLB_2022_nonnegative_endmembers.def(
      "co", &minerals::SLB_2022_nonnegative_endmembers::co);
  SLB_2022_nonnegative_endmembers.def(
      "coes", &minerals::SLB_2022_nonnegative_endmembers::coes);
  SLB_2022_nonnegative_endmembers.def(
      "crst", &minerals::SLB_2022_nonnegative_endmembers::crst);
  SLB_2022_nonnegative_endmembers.def(
      "di", &minerals::SLB_2022_nonnegative_endmembers::di);
  SLB_2022_nonnegative_endmembers.def(
      "en", &minerals::SLB_2022_nonnegative_endmembers::en);
  SLB_2022_nonnegative_endmembers.def(
      "fa", &minerals::SLB_2022_nonnegative_endmembers::fa);
  SLB_2022_nonnegative_endmembers.def(
      "fapv", &minerals::SLB_2022_nonnegative_endmembers::fapv);
  SLB_2022_nonnegative_endmembers.def(
      "fec2", &minerals::SLB_2022_nonnegative_endmembers::fec2);
  SLB_2022_nonnegative_endmembers.def(
      "fecf", &minerals::SLB_2022_nonnegative_endmembers::fecf);
  SLB_2022_nonnegative_endmembers.def(
      "feil", &minerals::SLB_2022_nonnegative_endmembers::feil);
  SLB_2022_nonnegative_endmembers.def(
      "fepv", &minerals::SLB_2022_nonnegative_endmembers::fepv);
  SLB_2022_nonnegative_endmembers.def(
      "feri", &minerals::SLB_2022_nonnegative_endmembers::feri);
  SLB_2022_nonnegative_endmembers.def(
      "fewa", &minerals::SLB_2022_nonnegative_endmembers::fewa);
  SLB_2022_nonnegative_endmembers.def(
      "flpv", &minerals::SLB_2022_nonnegative_endmembers::flpv);
  SLB_2022_nonnegative_endmembers.def(
      "fnal", &minerals::SLB_2022_nonnegative_endmembers::fnal);
  SLB_2022_nonnegative_endmembers.def(
      "fo", &minerals::SLB_2022_nonnegative_endmembers::fo);
  SLB_2022_nonnegative_endmembers.def(
      "fppv", &minerals::SLB_2022_nonnegative_endmembers::fppv);
  SLB_2022_nonnegative_endmembers.def(
      "fs", &minerals::SLB_2022_nonnegative_endmembers::fs);
  SLB_2022_nonnegative_endmembers.def(
      "gr", &minerals::SLB_2022_nonnegative_endmembers::gr);
  SLB_2022_nonnegative_endmembers.def(
      "hc", &minerals::SLB_2022_nonnegative_endmembers::hc);
  SLB_2022_nonnegative_endmembers.def(
      "he", &minerals::SLB_2022_nonnegative_endmembers::he);
  SLB_2022_nonnegative_endmembers.def(
      "hem", &minerals::SLB_2022_nonnegative_endmembers::hem);
  SLB_2022_nonnegative_endmembers.def(
      "hepv", &minerals::SLB_2022_nonnegative_endmembers::hepv);
  SLB_2022_nonnegative_endmembers.def(
      "hlpv", &minerals::SLB_2022_nonnegative_endmembers::hlpv);
  SLB_2022_nonnegative_endmembers.def(
      "hmag", &minerals::SLB_2022_nonnegative_endmembers::hmag);
  SLB_2022_nonnegative_endmembers.def(
      "hppv", &minerals::SLB_2022_nonnegative_endmembers::hppv);
  SLB_2022_nonnegative_endmembers.def(
      "jd", &minerals::SLB_2022_nonnegative_endmembers::jd);
  SLB_2022_nonnegative_endmembers.def(
      "ky", &minerals::SLB_2022_nonnegative_endmembers::ky);
  SLB_2022_nonnegative_endmembers.def(
      "lppv", &minerals::SLB_2022_nonnegative_endmembers::lppv);
  SLB_2022_nonnegative_endmembers.def(
      "mag", &minerals::SLB_2022_nonnegative_endmembers::mag);
  SLB_2022_nonnegative_endmembers.def(
      "mgc2", &minerals::SLB_2022_nonnegative_endmembers::mgc2);
  SLB_2022_nonnegative_endmembers.def(
      "mgcf", &minerals::SLB_2022_nonnegative_endmembers::mgcf);
  SLB_2022_nonnegative_endmembers.def(
      "mgil", &minerals::SLB_2022_nonnegative_endmembers::mgil);
  SLB_2022_nonnegative_endmembers.def(
      "mgmj", &minerals::SLB_2022_nonnegative_endmembers::mgmj);
  SLB_2022_nonnegative_endmembers.def(
      "mgpv", &minerals::SLB_2022_nonnegative_endmembers::mgpv);
  SLB_2022_nonnegative_endmembers.def(
      "mgri", &minerals::SLB_2022_nonnegative_endmembers::mgri);
  SLB_2022_nonnegative_endmembers.def(
      "mgts", &minerals::SLB_2022_nonnegative_endmembers::mgts);
  SLB_2022_nonnegative_endmembers.def(
      "mgwa", &minerals::SLB_2022_nonnegative_endmembers::mgwa);
  SLB_2022_nonnegative_endmembers.def(
      "mnal", &minerals::SLB_2022_nonnegative_endmembers::mnal);
  SLB_2022_nonnegative_endmembers.def(
      "mppv", &minerals::SLB_2022_nonnegative_endmembers::mppv);
  SLB_2022_nonnegative_endmembers.def(
      "nacf", &minerals::SLB_2022_nonnegative_endmembers::nacf);
  SLB_2022_nonnegative_endmembers.def(
      "namj", &minerals::SLB_2022_nonnegative_endmembers::namj);
  SLB_2022_nonnegative_endmembers.def(
      "neph", &minerals::SLB_2022_nonnegative_endmembers::neph);
  SLB_2022_nonnegative_endmembers.def(
      "nnal", &minerals::SLB_2022_nonnegative_endmembers::nnal);
  SLB_2022_nonnegative_endmembers.def(
      "odi", &minerals::SLB_2022_nonnegative_endmembers::odi);
  SLB_2022_nonnegative_endmembers.def(
      "pe", &minerals::SLB_2022_nonnegative_endmembers::pe);
  SLB_2022_nonnegative_endmembers.def(
      "py", &minerals::SLB_2022_nonnegative_endmembers::py);
  SLB_2022_nonnegative_endmembers.def(
      "qtz", &minerals::SLB_2022_nonnegative_endmembers::qtz);
  SLB_2022_nonnegative_endmembers.def(
      "sp", &minerals::SLB_2022_nonnegative_endmembers::sp);
  SLB_2022_nonnegative_endmembers.def(
      "st", &minerals::SLB_2022_nonnegative_endmembers::st);
  SLB_2022_nonnegative_endmembers.def(
      "wu", &minerals::SLB_2022_nonnegative_endmembers::wu);
  SLB_2022_nonnegative_endmembers.def(
      "wuls", &minerals::SLB_2022_nonnegative_endmembers::wuls);
  SLB_2022_nonnegative_endmembers.def(
      "c2c_pyroxene", &minerals::SLB_2022_nonnegative_endmembers::c2c_pyroxene);
  SLB_2022_nonnegative_endmembers.def(
      "calcium_ferrite_structured_phase",
      &minerals::SLB_2022_nonnegative_endmembers::
          calcium_ferrite_structured_phase);
  SLB_2022_nonnegative_endmembers.def(
      "clinopyroxene",
      &minerals::SLB_2022_nonnegative_endmembers::clinopyroxene);
  SLB_2022_nonnegative_endmembers.def(
      "garnet", &minerals::SLB_2022_nonnegative_endmembers::garnet);
  SLB_2022_nonnegative_endmembers.def(
      "ilmenite", &minerals::SLB_2022_nonnegative_endmembers::ilmenite);
  SLB_2022_nonnegative_endmembers.def(
      "ferropericlase",
      &minerals::SLB_2022_nonnegative_endmembers::ferropericlase);
  SLB_2022_nonnegative_endmembers.def(
      "new_aluminous_phase",
      &minerals::SLB_2022_nonnegative_endmembers::new_aluminous_phase);
  SLB_2022_nonnegative_endmembers.def(
      "olivine", &minerals::SLB_2022_nonnegative_endmembers::olivine);
  SLB_2022_nonnegative_endmembers.def(
      "orthopyroxene",
      &minerals::SLB_2022_nonnegative_endmembers::orthopyroxene);
  SLB_2022_nonnegative_endmembers.def(
      "plagioclase", &minerals::SLB_2022_nonnegative_endmembers::plagioclase);
  SLB_2022_nonnegative_endmembers.def(
      "post_perovskite",
      &minerals::SLB_2022_nonnegative_endmembers::post_perovskite);
  SLB_2022_nonnegative_endmembers.def(
      "bridgmanite", &minerals::SLB_2022_nonnegative_endmembers::bridgmanite);
  SLB_2022_nonnegative_endmembers.def(
      "ringwoodite", &minerals::SLB_2022_nonnegative_endmembers::ringwoodite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_fe_aluminous_spinel",
      &minerals::SLB_2022_nonnegative_endmembers::mg_fe_aluminous_spinel);
  SLB_2022_nonnegative_endmembers.def(
      "wadsleyite", &minerals::SLB_2022_nonnegative_endmembers::wadsleyite);
  SLB_2022_nonnegative_endmembers.def(
      "albite", &minerals::SLB_2022_nonnegative_endmembers::albite);
  SLB_2022_nonnegative_endmembers.def(
      "almandine", &minerals::SLB_2022_nonnegative_endmembers::almandine);
  SLB_2022_nonnegative_endmembers.def(
      "al_perovskite",
      &minerals::SLB_2022_nonnegative_endmembers::al_perovskite);
  SLB_2022_nonnegative_endmembers.def(
      "anorthite", &minerals::SLB_2022_nonnegative_endmembers::anorthite);
  SLB_2022_nonnegative_endmembers.def(
      "alpha_nao2_phase",
      &minerals::SLB_2022_nonnegative_endmembers::alpha_nao2_phase);
  SLB_2022_nonnegative_endmembers.def(
      "alpha_pbo_2_sio_2",
      &minerals::SLB_2022_nonnegative_endmembers::alpha_pbo_2_sio_2);
  SLB_2022_nonnegative_endmembers.def(
      "al_post_perovskite",
      &minerals::SLB_2022_nonnegative_endmembers::al_post_perovskite);
  SLB_2022_nonnegative_endmembers.def(
      "ca_perovskite",
      &minerals::SLB_2022_nonnegative_endmembers::ca_perovskite);
  SLB_2022_nonnegative_endmembers.def(
      "lime_tschermak",
      &minerals::SLB_2022_nonnegative_endmembers::lime_tschermak);
  SLB_2022_nonnegative_endmembers.def(
      "clinoenstatite",
      &minerals::SLB_2022_nonnegative_endmembers::clinoenstatite);
  SLB_2022_nonnegative_endmembers.def(
      "corundum", &minerals::SLB_2022_nonnegative_endmembers::corundum);
  SLB_2022_nonnegative_endmembers.def(
      "coesite", &minerals::SLB_2022_nonnegative_endmembers::coesite);
  SLB_2022_nonnegative_endmembers.def(
      "cristobalite", &minerals::SLB_2022_nonnegative_endmembers::cristobalite);
  SLB_2022_nonnegative_endmembers.def(
      "diopside", &minerals::SLB_2022_nonnegative_endmembers::diopside);
  SLB_2022_nonnegative_endmembers.def(
      "enstatite", &minerals::SLB_2022_nonnegative_endmembers::enstatite);
  SLB_2022_nonnegative_endmembers.def(
      "fayalite", &minerals::SLB_2022_nonnegative_endmembers::fayalite);
  SLB_2022_nonnegative_endmembers.def(
      "fealo3_perovskite_hs",
      &minerals::SLB_2022_nonnegative_endmembers::fealo3_perovskite_hs);
  SLB_2022_nonnegative_endmembers.def(
      "hp_clinoferrosilite",
      &minerals::SLB_2022_nonnegative_endmembers::hp_clinoferrosilite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_ca_ferrite",
      &minerals::SLB_2022_nonnegative_endmembers::fe_ca_ferrite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_akimotoite",
      &minerals::SLB_2022_nonnegative_endmembers::fe_akimotoite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_perovskite",
      &minerals::SLB_2022_nonnegative_endmembers::fe_perovskite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_ringwoodite",
      &minerals::SLB_2022_nonnegative_endmembers::fe_ringwoodite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_wadsleyite",
      &minerals::SLB_2022_nonnegative_endmembers::fe_wadsleyite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_perovskite_low_spin",
      &minerals::SLB_2022_nonnegative_endmembers::fe_perovskite_low_spin);
  SLB_2022_nonnegative_endmembers.def(
      "fe_nal_phase", &minerals::SLB_2022_nonnegative_endmembers::fe_nal_phase);
  SLB_2022_nonnegative_endmembers.def(
      "forsterite", &minerals::SLB_2022_nonnegative_endmembers::forsterite);
  SLB_2022_nonnegative_endmembers.def(
      "fe_postperovskite",
      &minerals::SLB_2022_nonnegative_endmembers::fe_postperovskite);
  SLB_2022_nonnegative_endmembers.def(
      "ferrosilite", &minerals::SLB_2022_nonnegative_endmembers::ferrosilite);
  SLB_2022_nonnegative_endmembers.def(
      "grossular", &minerals::SLB_2022_nonnegative_endmembers::grossular);
  SLB_2022_nonnegative_endmembers.def(
      "hercynite", &minerals::SLB_2022_nonnegative_endmembers::hercynite);
  SLB_2022_nonnegative_endmembers.def(
      "hedenbergite", &minerals::SLB_2022_nonnegative_endmembers::hedenbergite);
  SLB_2022_nonnegative_endmembers.def(
      "hematite", &minerals::SLB_2022_nonnegative_endmembers::hematite);
  SLB_2022_nonnegative_endmembers.def(
      "fe2o3_perovskite_hs",
      &minerals::SLB_2022_nonnegative_endmembers::fe2o3_perovskite_hs);
  SLB_2022_nonnegative_endmembers.def(
      "fe2o3_perovskite_ls",
      &minerals::SLB_2022_nonnegative_endmembers::fe2o3_perovskite_ls);
  SLB_2022_nonnegative_endmembers.def(
      "high_pressure_magnetit",
      &minerals::SLB_2022_nonnegative_endmembers::high_pressure_magnetit);
  SLB_2022_nonnegative_endmembers.def(
      "hs_fe2o3_post_perovski",
      &minerals::SLB_2022_nonnegative_endmembers::hs_fe2o3_post_perovski);
  SLB_2022_nonnegative_endmembers.def(
      "jadeite", &minerals::SLB_2022_nonnegative_endmembers::jadeite);
  SLB_2022_nonnegative_endmembers.def(
      "kyanite", &minerals::SLB_2022_nonnegative_endmembers::kyanite);
  SLB_2022_nonnegative_endmembers.def(
      "ls_fe2o3_post_perovski",
      &minerals::SLB_2022_nonnegative_endmembers::ls_fe2o3_post_perovski);
  SLB_2022_nonnegative_endmembers.def(
      "magnetite", &minerals::SLB_2022_nonnegative_endmembers::magnetite);
  SLB_2022_nonnegative_endmembers.def(
      "hp_clinoenstatite",
      &minerals::SLB_2022_nonnegative_endmembers::hp_clinoenstatite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_ca_ferrite",
      &minerals::SLB_2022_nonnegative_endmembers::mg_ca_ferrite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_akimotoite",
      &minerals::SLB_2022_nonnegative_endmembers::mg_akimotoite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_majorite", &minerals::SLB_2022_nonnegative_endmembers::mg_majorite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_perovskite",
      &minerals::SLB_2022_nonnegative_endmembers::mg_perovskite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_ringwoodite",
      &minerals::SLB_2022_nonnegative_endmembers::mg_ringwoodite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_tschermaks",
      &minerals::SLB_2022_nonnegative_endmembers::mg_tschermaks);
  SLB_2022_nonnegative_endmembers.def(
      "mg_wadsleyite",
      &minerals::SLB_2022_nonnegative_endmembers::mg_wadsleyite);
  SLB_2022_nonnegative_endmembers.def(
      "mg_nal_phase", &minerals::SLB_2022_nonnegative_endmembers::mg_nal_phase);
  SLB_2022_nonnegative_endmembers.def(
      "mg_postperovskite",
      &minerals::SLB_2022_nonnegative_endmembers::mg_postperovskite);
  SLB_2022_nonnegative_endmembers.def(
      "na_ca_ferrite",
      &minerals::SLB_2022_nonnegative_endmembers::na_ca_ferrite);
  SLB_2022_nonnegative_endmembers.def(
      "na_majorite", &minerals::SLB_2022_nonnegative_endmembers::na_majorite);
  SLB_2022_nonnegative_endmembers.def(
      "nepheline", &minerals::SLB_2022_nonnegative_endmembers::nepheline);
  SLB_2022_nonnegative_endmembers.def(
      "na_nal_phase", &minerals::SLB_2022_nonnegative_endmembers::na_nal_phase);
  SLB_2022_nonnegative_endmembers.def(
      "ortho_diopside",
      &minerals::SLB_2022_nonnegative_endmembers::ortho_diopside);
  SLB_2022_nonnegative_endmembers.def(
      "periclase", &minerals::SLB_2022_nonnegative_endmembers::periclase);
  SLB_2022_nonnegative_endmembers.def(
      "pyrope", &minerals::SLB_2022_nonnegative_endmembers::pyrope);
  SLB_2022_nonnegative_endmembers.def(
      "quartz", &minerals::SLB_2022_nonnegative_endmembers::quartz);
  SLB_2022_nonnegative_endmembers.def(
      "spinel", &minerals::SLB_2022_nonnegative_endmembers::spinel);
  SLB_2022_nonnegative_endmembers.def(
      "stishovite", &minerals::SLB_2022_nonnegative_endmembers::stishovite);
  SLB_2022_nonnegative_endmembers.def(
      "wustite", &minerals::SLB_2022_nonnegative_endmembers::wustite);
  SLB_2022_nonnegative_endmembers.def(
      "wustite_low_spin",
      &minerals::SLB_2022_nonnegative_endmembers::wustite_low_spin);
  SLB_2022_nonnegative_endmembers.def(
      "c2c", &minerals::SLB_2022_nonnegative_endmembers::c2c);
  SLB_2022_nonnegative_endmembers.def(
      "cf", &minerals::SLB_2022_nonnegative_endmembers::cf);
  SLB_2022_nonnegative_endmembers.def(
      "cpx", &minerals::SLB_2022_nonnegative_endmembers::cpx);
  SLB_2022_nonnegative_endmembers.def(
      "gt", &minerals::SLB_2022_nonnegative_endmembers::gt);
  SLB_2022_nonnegative_endmembers.def(
      "il", &minerals::SLB_2022_nonnegative_endmembers::il);
  SLB_2022_nonnegative_endmembers.def(
      "mw", &minerals::SLB_2022_nonnegative_endmembers::mw);
  SLB_2022_nonnegative_endmembers.def(
      "nal", &minerals::SLB_2022_nonnegative_endmembers::nal);
  SLB_2022_nonnegative_endmembers.def(
      "ol", &minerals::SLB_2022_nonnegative_endmembers::ol);
  SLB_2022_nonnegative_endmembers.def(
      "opx", &minerals::SLB_2022_nonnegative_endmembers::opx);
  SLB_2022_nonnegative_endmembers.def(
      "plg", &minerals::SLB_2022_nonnegative_endmembers::plg);
  SLB_2022_nonnegative_endmembers.def(
      "ppv", &minerals::SLB_2022_nonnegative_endmembers::ppv);
  SLB_2022_nonnegative_endmembers.def(
      "pv", &minerals::SLB_2022_nonnegative_endmembers::pv);
  SLB_2022_nonnegative_endmembers.def(
      "ri", &minerals::SLB_2022_nonnegative_endmembers::ri);
  SLB_2022_nonnegative_endmembers.def(
      "wa", &minerals::SLB_2022_nonnegative_endmembers::wa);
  auto SLB_2024_nonnegative_endmembers = catalog.def_submodule(
      "SLB_2024_nonnegative_endmembers",
      "SLB models with nonnegative endmember amounts in equilibrium.");
  SLB_2024_nonnegative_endmembers.attr("phase_aliases") =
      minerals::SLB_2024::phase_aliases();
  SLB_2024_nonnegative_endmembers.def(
      "ab", &minerals::SLB_2024_nonnegative_endmembers::ab);
  SLB_2024_nonnegative_endmembers.def(
      "acm", &minerals::SLB_2024_nonnegative_endmembers::acm);
  SLB_2024_nonnegative_endmembers.def(
      "al", &minerals::SLB_2024_nonnegative_endmembers::al);
  SLB_2024_nonnegative_endmembers.def(
      "alpv", &minerals::SLB_2024_nonnegative_endmembers::alpv);
  SLB_2024_nonnegative_endmembers.def(
      "an", &minerals::SLB_2024_nonnegative_endmembers::an);
  SLB_2024_nonnegative_endmembers.def(
      "anao", &minerals::SLB_2024_nonnegative_endmembers::anao);
  SLB_2024_nonnegative_endmembers.def(
      "andr", &minerals::SLB_2024_nonnegative_endmembers::andr);
  SLB_2024_nonnegative_endmembers.def(
      "apbo", &minerals::SLB_2024_nonnegative_endmembers::apbo);
  SLB_2024_nonnegative_endmembers.def(
      "appv", &minerals::SLB_2024_nonnegative_endmembers::appv);
  SLB_2024_nonnegative_endmembers.def(
      "capv", &minerals::SLB_2024_nonnegative_endmembers::capv);
  SLB_2024_nonnegative_endmembers.def(
      "cats", &minerals::SLB_2024_nonnegative_endmembers::cats);
  SLB_2024_nonnegative_endmembers.def(
      "cen", &minerals::SLB_2024_nonnegative_endmembers::cen);
  SLB_2024_nonnegative_endmembers.def(
      "co", &minerals::SLB_2024_nonnegative_endmembers::co);
  SLB_2024_nonnegative_endmembers.def(
      "coes", &minerals::SLB_2024_nonnegative_endmembers::coes);
  SLB_2024_nonnegative_endmembers.def(
      "cppv", &minerals::SLB_2024_nonnegative_endmembers::cppv);
  SLB_2024_nonnegative_endmembers.def(
      "crcf", &minerals::SLB_2024_nonnegative_endmembers::crcf);
  SLB_2024_nonnegative_endmembers.def(
      "crpv", &minerals::SLB_2024_nonnegative_endmembers::crpv);
  SLB_2024_nonnegative_endmembers.def(
      "di", &minerals::SLB_2024_nonnegative_endmembers::di);
  SLB_2024_nonnegative_endmembers.def(
      "en", &minerals::SLB_2024_nonnegative_endmembers::en);
  SLB_2024_nonnegative_endmembers.def(
      "esk", &minerals::SLB_2024_nonnegative_endmembers::esk);
  SLB_2024_nonnegative_endmembers.def(
      "fa", &minerals::SLB_2024_nonnegative_endmembers::fa);
  SLB_2024_nonnegative_endmembers.def(
      "fapv", &minerals::SLB_2024_nonnegative_endmembers::fapv);
  SLB_2024_nonnegative_endmembers.def(
      "fea", &minerals::SLB_2024_nonnegative_endmembers::fea);
  SLB_2024_nonnegative_endmembers.def(
      "fec2", &minerals::SLB_2024_nonnegative_endmembers::fec2);
  SLB_2024_nonnegative_endmembers.def(
      "fecf", &minerals::SLB_2024_nonnegative_endmembers::fecf);
  SLB_2024_nonnegative_endmembers.def(
      "fee", &minerals::SLB_2024_nonnegative_endmembers::fee);
  SLB_2024_nonnegative_endmembers.def(
      "feg", &minerals::SLB_2024_nonnegative_endmembers::feg);
  SLB_2024_nonnegative_endmembers.def(
      "feil", &minerals::SLB_2024_nonnegative_endmembers::feil);
  SLB_2024_nonnegative_endmembers.def(
      "fepv", &minerals::SLB_2024_nonnegative_endmembers::fepv);
  SLB_2024_nonnegative_endmembers.def(
      "feri", &minerals::SLB_2024_nonnegative_endmembers::feri);
  SLB_2024_nonnegative_endmembers.def(
      "fewa", &minerals::SLB_2024_nonnegative_endmembers::fewa);
  SLB_2024_nonnegative_endmembers.def(
      "fnal", &minerals::SLB_2024_nonnegative_endmembers::fnal);
  SLB_2024_nonnegative_endmembers.def(
      "fo", &minerals::SLB_2024_nonnegative_endmembers::fo);
  SLB_2024_nonnegative_endmembers.def(
      "fppv", &minerals::SLB_2024_nonnegative_endmembers::fppv);
  SLB_2024_nonnegative_endmembers.def(
      "fs", &minerals::SLB_2024_nonnegative_endmembers::fs);
  SLB_2024_nonnegative_endmembers.def(
      "gr", &minerals::SLB_2024_nonnegative_endmembers::gr);
  SLB_2024_nonnegative_endmembers.def(
      "hc", &minerals::SLB_2024_nonnegative_endmembers::hc);
  SLB_2024_nonnegative_endmembers.def(
      "he", &minerals::SLB_2024_nonnegative_endmembers::he);
  SLB_2024_nonnegative_endmembers.def(
      "hem", &minerals::SLB_2024_nonnegative_endmembers::hem);
  SLB_2024_nonnegative_endmembers.def(
      "hepv", &minerals::SLB_2024_nonnegative_endmembers::hepv);
  SLB_2024_nonnegative_endmembers.def(
      "hlpv", &minerals::SLB_2024_nonnegative_endmembers::hlpv);
  SLB_2024_nonnegative_endmembers.def(
      "hmag", &minerals::SLB_2024_nonnegative_endmembers::hmag);
  SLB_2024_nonnegative_endmembers.def(
      "hppv", &minerals::SLB_2024_nonnegative_endmembers::hppv);
  SLB_2024_nonnegative_endmembers.def(
      "jd", &minerals::SLB_2024_nonnegative_endmembers::jd);
  SLB_2024_nonnegative_endmembers.def(
      "knor", &minerals::SLB_2024_nonnegative_endmembers::knor);
  SLB_2024_nonnegative_endmembers.def(
      "ky", &minerals::SLB_2024_nonnegative_endmembers::ky);
  SLB_2024_nonnegative_endmembers.def(
      "lppv", &minerals::SLB_2024_nonnegative_endmembers::lppv);
  SLB_2024_nonnegative_endmembers.def(
      "mag", &minerals::SLB_2024_nonnegative_endmembers::mag);
  SLB_2024_nonnegative_endmembers.def(
      "mgc2", &minerals::SLB_2024_nonnegative_endmembers::mgc2);
  SLB_2024_nonnegative_endmembers.def(
      "mgcf", &minerals::SLB_2024_nonnegative_endmembers::mgcf);
  SLB_2024_nonnegative_endmembers.def(
      "mgil", &minerals::SLB_2024_nonnegative_endmembers::mgil);
  SLB_2024_nonnegative_endmembers.def(
      "mgmj", &minerals::SLB_2024_nonnegative_endmembers::mgmj);
  SLB_2024_nonnegative_endmembers.def(
      "mgpv", &minerals::SLB_2024_nonnegative_endmembers::mgpv);
  SLB_2024_nonnegative_endmembers.def(
      "mgri", &minerals::SLB_2024_nonnegative_endmembers::mgri);
  SLB_2024_nonnegative_endmembers.def(
      "mgts", &minerals::SLB_2024_nonnegative_endmembers::mgts);
  SLB_2024_nonnegative_endmembers.def(
      "mgwa", &minerals::SLB_2024_nonnegative_endmembers::mgwa);
  SLB_2024_nonnegative_endmembers.def(
      "mnal", &minerals::SLB_2024_nonnegative_endmembers::mnal);
  SLB_2024_nonnegative_endmembers.def(
      "mppv", &minerals::SLB_2024_nonnegative_endmembers::mppv);
  SLB_2024_nonnegative_endmembers.def(
      "nacf", &minerals::SLB_2024_nonnegative_endmembers::nacf);
  SLB_2024_nonnegative_endmembers.def(
      "namj", &minerals::SLB_2024_nonnegative_endmembers::namj);
  SLB_2024_nonnegative_endmembers.def(
      "neph", &minerals::SLB_2024_nonnegative_endmembers::neph);
  SLB_2024_nonnegative_endmembers.def(
      "nnal", &minerals::SLB_2024_nonnegative_endmembers::nnal);
  SLB_2024_nonnegative_endmembers.def(
      "odi", &minerals::SLB_2024_nonnegative_endmembers::odi);
  SLB_2024_nonnegative_endmembers.def(
      "pe", &minerals::SLB_2024_nonnegative_endmembers::pe);
  SLB_2024_nonnegative_endmembers.def(
      "picr", &minerals::SLB_2024_nonnegative_endmembers::picr);
  SLB_2024_nonnegative_endmembers.def(
      "pwo", &minerals::SLB_2024_nonnegative_endmembers::pwo);
  SLB_2024_nonnegative_endmembers.def(
      "py", &minerals::SLB_2024_nonnegative_endmembers::py);
  SLB_2024_nonnegative_endmembers.def(
      "qtz", &minerals::SLB_2024_nonnegative_endmembers::qtz);
  SLB_2024_nonnegative_endmembers.def(
      "smag", &minerals::SLB_2024_nonnegative_endmembers::smag);
  SLB_2024_nonnegative_endmembers.def(
      "sp", &minerals::SLB_2024_nonnegative_endmembers::sp);
  SLB_2024_nonnegative_endmembers.def(
      "st", &minerals::SLB_2024_nonnegative_endmembers::st);
  SLB_2024_nonnegative_endmembers.def(
      "wo", &minerals::SLB_2024_nonnegative_endmembers::wo);
  SLB_2024_nonnegative_endmembers.def(
      "wu", &minerals::SLB_2024_nonnegative_endmembers::wu);
  SLB_2024_nonnegative_endmembers.def(
      "wuls", &minerals::SLB_2024_nonnegative_endmembers::wuls);
  SLB_2024_nonnegative_endmembers.def(
      "c2c_pyroxene", &minerals::SLB_2024_nonnegative_endmembers::c2c_pyroxene);
  SLB_2024_nonnegative_endmembers.def(
      "calcium_ferrite_structured_phase",
      &minerals::SLB_2024_nonnegative_endmembers::
          calcium_ferrite_structured_phase);
  SLB_2024_nonnegative_endmembers.def(
      "clinopyroxene",
      &minerals::SLB_2024_nonnegative_endmembers::clinopyroxene);
  SLB_2024_nonnegative_endmembers.def(
      "garnet", &minerals::SLB_2024_nonnegative_endmembers::garnet);
  SLB_2024_nonnegative_endmembers.def(
      "ilmenite", &minerals::SLB_2024_nonnegative_endmembers::ilmenite);
  SLB_2024_nonnegative_endmembers.def(
      "ferropericlase",
      &minerals::SLB_2024_nonnegative_endmembers::ferropericlase);
  SLB_2024_nonnegative_endmembers.def(
      "ferropericlase_relaxed",
      &minerals::SLB_2024_nonnegative_endmembers::ferropericlase_relaxed);
  SLB_2024_nonnegative_endmembers.def(
      "new_aluminous_phase",
      &minerals::SLB_2024_nonnegative_endmembers::new_aluminous_phase);
  SLB_2024_nonnegative_endmembers.def(
      "olivine", &minerals::SLB_2024_nonnegative_endmembers::olivine);
  SLB_2024_nonnegative_endmembers.def(
      "orthopyroxene",
      &minerals::SLB_2024_nonnegative_endmembers::orthopyroxene);
  SLB_2024_nonnegative_endmembers.def(
      "plagioclase", &minerals::SLB_2024_nonnegative_endmembers::plagioclase);
  SLB_2024_nonnegative_endmembers.def(
      "post_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::post_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "bridgmanite", &minerals::SLB_2024_nonnegative_endmembers::bridgmanite);
  SLB_2024_nonnegative_endmembers.def(
      "bridgmanite_relaxed",
      &minerals::SLB_2024_nonnegative_endmembers::bridgmanite_relaxed);
  SLB_2024_nonnegative_endmembers.def(
      "ringwoodite", &minerals::SLB_2024_nonnegative_endmembers::ringwoodite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_fe_aluminous_spinel",
      &minerals::SLB_2024_nonnegative_endmembers::mg_fe_aluminous_spinel);
  SLB_2024_nonnegative_endmembers.def(
      "wadsleyite", &minerals::SLB_2024_nonnegative_endmembers::wadsleyite);
  SLB_2024_nonnegative_endmembers.def(
      "albite", &minerals::SLB_2024_nonnegative_endmembers::albite);
  SLB_2024_nonnegative_endmembers.def(
      "acmite", &minerals::SLB_2024_nonnegative_endmembers::acmite);
  SLB_2024_nonnegative_endmembers.def(
      "almandine", &minerals::SLB_2024_nonnegative_endmembers::almandine);
  SLB_2024_nonnegative_endmembers.def(
      "al_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::al_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "anorthite", &minerals::SLB_2024_nonnegative_endmembers::anorthite);
  SLB_2024_nonnegative_endmembers.def(
      "alpha_nao2_phase",
      &minerals::SLB_2024_nonnegative_endmembers::alpha_nao2_phase);
  SLB_2024_nonnegative_endmembers.def(
      "grossular", &minerals::SLB_2024_nonnegative_endmembers::grossular);
  SLB_2024_nonnegative_endmembers.def(
      "alpha_pbo_2_sio_2",
      &minerals::SLB_2024_nonnegative_endmembers::alpha_pbo_2_sio_2);
  SLB_2024_nonnegative_endmembers.def(
      "al_post_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::al_post_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "ca_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::ca_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "lime_tschermak",
      &minerals::SLB_2024_nonnegative_endmembers::lime_tschermak);
  SLB_2024_nonnegative_endmembers.def(
      "clinoenstatite",
      &minerals::SLB_2024_nonnegative_endmembers::clinoenstatite);
  SLB_2024_nonnegative_endmembers.def(
      "corundum", &minerals::SLB_2024_nonnegative_endmembers::corundum);
  SLB_2024_nonnegative_endmembers.def(
      "coesite", &minerals::SLB_2024_nonnegative_endmembers::coesite);
  SLB_2024_nonnegative_endmembers.def(
      "cr_post_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::cr_post_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "cr_ca_ferrite",
      &minerals::SLB_2024_nonnegative_endmembers::cr_ca_ferrite);
  SLB_2024_nonnegative_endmembers.def(
      "cr_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::cr_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "diopside", &minerals::SLB_2024_nonnegative_endmembers::diopside);
  SLB_2024_nonnegative_endmembers.def(
      "enstatite", &minerals::SLB_2024_nonnegative_endmembers::enstatite);
  SLB_2024_nonnegative_endmembers.def(
      "eskolaite", &minerals::SLB_2024_nonnegative_endmembers::eskolaite);
  SLB_2024_nonnegative_endmembers.def(
      "fayalite", &minerals::SLB_2024_nonnegative_endmembers::fayalite);
  SLB_2024_nonnegative_endmembers.def(
      "fealo3_perovskite_hs",
      &minerals::SLB_2024_nonnegative_endmembers::fealo3_perovskite_hs);
  SLB_2024_nonnegative_endmembers.def(
      "alpha_bcc_iron",
      &minerals::SLB_2024_nonnegative_endmembers::alpha_bcc_iron);
  SLB_2024_nonnegative_endmembers.def(
      "hp_clinoferrosilite",
      &minerals::SLB_2024_nonnegative_endmembers::hp_clinoferrosilite);
  SLB_2024_nonnegative_endmembers.def(
      "fe_ca_ferrite",
      &minerals::SLB_2024_nonnegative_endmembers::fe_ca_ferrite);
  SLB_2024_nonnegative_endmembers.def(
      "epsilon_hcp_iron",
      &minerals::SLB_2024_nonnegative_endmembers::epsilon_hcp_iron);
  SLB_2024_nonnegative_endmembers.def(
      "gamma_fcc_iron",
      &minerals::SLB_2024_nonnegative_endmembers::gamma_fcc_iron);
  SLB_2024_nonnegative_endmembers.def(
      "fe_akimotoite",
      &minerals::SLB_2024_nonnegative_endmembers::fe_akimotoite);
  SLB_2024_nonnegative_endmembers.def(
      "fe_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::fe_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "fe_ringwoodite",
      &minerals::SLB_2024_nonnegative_endmembers::fe_ringwoodite);
  SLB_2024_nonnegative_endmembers.def(
      "fe_wadsleyite",
      &minerals::SLB_2024_nonnegative_endmembers::fe_wadsleyite);
  SLB_2024_nonnegative_endmembers.def(
      "fe_nal_phase", &minerals::SLB_2024_nonnegative_endmembers::fe_nal_phase);
  SLB_2024_nonnegative_endmembers.def(
      "forsterite", &minerals::SLB_2024_nonnegative_endmembers::forsterite);
  SLB_2024_nonnegative_endmembers.def(
      "fe_postperovskite",
      &minerals::SLB_2024_nonnegative_endmembers::fe_postperovskite);
  SLB_2024_nonnegative_endmembers.def(
      "ferrosilite", &minerals::SLB_2024_nonnegative_endmembers::ferrosilite);
  SLB_2024_nonnegative_endmembers.def(
      "hercynite", &minerals::SLB_2024_nonnegative_endmembers::hercynite);
  SLB_2024_nonnegative_endmembers.def(
      "hedenbergite", &minerals::SLB_2024_nonnegative_endmembers::hedenbergite);
  SLB_2024_nonnegative_endmembers.def(
      "hematite", &minerals::SLB_2024_nonnegative_endmembers::hematite);
  SLB_2024_nonnegative_endmembers.def(
      "fe2o3_perovskite_hs",
      &minerals::SLB_2024_nonnegative_endmembers::fe2o3_perovskite_hs);
  SLB_2024_nonnegative_endmembers.def(
      "fe2o3_perovskite_ls",
      &minerals::SLB_2024_nonnegative_endmembers::fe2o3_perovskite_ls);
  SLB_2024_nonnegative_endmembers.def(
      "high_pressure_magnetit",
      &minerals::SLB_2024_nonnegative_endmembers::high_pressure_magnetit);
  SLB_2024_nonnegative_endmembers.def(
      "hs_fe2o3_post_perovski",
      &minerals::SLB_2024_nonnegative_endmembers::hs_fe2o3_post_perovski);
  SLB_2024_nonnegative_endmembers.def(
      "jadeite", &minerals::SLB_2024_nonnegative_endmembers::jadeite);
  SLB_2024_nonnegative_endmembers.def(
      "knorringite", &minerals::SLB_2024_nonnegative_endmembers::knorringite);
  SLB_2024_nonnegative_endmembers.def(
      "kyanite", &minerals::SLB_2024_nonnegative_endmembers::kyanite);
  SLB_2024_nonnegative_endmembers.def(
      "ls_fe2o3_post_perovski",
      &minerals::SLB_2024_nonnegative_endmembers::ls_fe2o3_post_perovski);
  SLB_2024_nonnegative_endmembers.def(
      "magnetite", &minerals::SLB_2024_nonnegative_endmembers::magnetite);
  SLB_2024_nonnegative_endmembers.def(
      "hp_clinoenstatite",
      &minerals::SLB_2024_nonnegative_endmembers::hp_clinoenstatite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_ca_ferrite",
      &minerals::SLB_2024_nonnegative_endmembers::mg_ca_ferrite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_akimotoite",
      &minerals::SLB_2024_nonnegative_endmembers::mg_akimotoite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_majorite", &minerals::SLB_2024_nonnegative_endmembers::mg_majorite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_perovskite",
      &minerals::SLB_2024_nonnegative_endmembers::mg_perovskite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_ringwoodite",
      &minerals::SLB_2024_nonnegative_endmembers::mg_ringwoodite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_tschermaks",
      &minerals::SLB_2024_nonnegative_endmembers::mg_tschermaks);
  SLB_2024_nonnegative_endmembers.def(
      "mg_wadsleyite",
      &minerals::SLB_2024_nonnegative_endmembers::mg_wadsleyite);
  SLB_2024_nonnegative_endmembers.def(
      "mg_nal_phase", &minerals::SLB_2024_nonnegative_endmembers::mg_nal_phase);
  SLB_2024_nonnegative_endmembers.def(
      "mg_postperovskite",
      &minerals::SLB_2024_nonnegative_endmembers::mg_postperovskite);
  SLB_2024_nonnegative_endmembers.def(
      "na_ca_ferrite",
      &minerals::SLB_2024_nonnegative_endmembers::na_ca_ferrite);
  SLB_2024_nonnegative_endmembers.def(
      "na_majorite", &minerals::SLB_2024_nonnegative_endmembers::na_majorite);
  SLB_2024_nonnegative_endmembers.def(
      "nepheline", &minerals::SLB_2024_nonnegative_endmembers::nepheline);
  SLB_2024_nonnegative_endmembers.def(
      "na_nal_phase", &minerals::SLB_2024_nonnegative_endmembers::na_nal_phase);
  SLB_2024_nonnegative_endmembers.def(
      "ortho_diopside",
      &minerals::SLB_2024_nonnegative_endmembers::ortho_diopside);
  SLB_2024_nonnegative_endmembers.def(
      "periclase", &minerals::SLB_2024_nonnegative_endmembers::periclase);
  SLB_2024_nonnegative_endmembers.def(
      "pircochromite",
      &minerals::SLB_2024_nonnegative_endmembers::pircochromite);
  SLB_2024_nonnegative_endmembers.def(
      "pseudo_wollastonite",
      &minerals::SLB_2024_nonnegative_endmembers::pseudo_wollastonite);
  SLB_2024_nonnegative_endmembers.def(
      "pyrope", &minerals::SLB_2024_nonnegative_endmembers::pyrope);
  SLB_2024_nonnegative_endmembers.def(
      "quartz", &minerals::SLB_2024_nonnegative_endmembers::quartz);
  SLB_2024_nonnegative_endmembers.def(
      "spinel", &minerals::SLB_2024_nonnegative_endmembers::spinel);
  SLB_2024_nonnegative_endmembers.def(
      "stishovite", &minerals::SLB_2024_nonnegative_endmembers::stishovite);
  SLB_2024_nonnegative_endmembers.def(
      "wollastonite", &minerals::SLB_2024_nonnegative_endmembers::wollastonite);
  SLB_2024_nonnegative_endmembers.def(
      "wustite", &minerals::SLB_2024_nonnegative_endmembers::wustite);
  SLB_2024_nonnegative_endmembers.def(
      "wustite_low_spin",
      &minerals::SLB_2024_nonnegative_endmembers::wustite_low_spin);
  SLB_2024_nonnegative_endmembers.def(
      "c2c", &minerals::SLB_2024_nonnegative_endmembers::c2c);
  SLB_2024_nonnegative_endmembers.def(
      "cf", &minerals::SLB_2024_nonnegative_endmembers::cf);
  SLB_2024_nonnegative_endmembers.def(
      "cpx", &minerals::SLB_2024_nonnegative_endmembers::cpx);
  SLB_2024_nonnegative_endmembers.def(
      "gt", &minerals::SLB_2024_nonnegative_endmembers::gt);
  SLB_2024_nonnegative_endmembers.def(
      "il", &minerals::SLB_2024_nonnegative_endmembers::il);
  SLB_2024_nonnegative_endmembers.def(
      "mw", &minerals::SLB_2024_nonnegative_endmembers::mw);
  SLB_2024_nonnegative_endmembers.def(
      "nal", &minerals::SLB_2024_nonnegative_endmembers::nal);
  SLB_2024_nonnegative_endmembers.def(
      "ol", &minerals::SLB_2024_nonnegative_endmembers::ol);
  SLB_2024_nonnegative_endmembers.def(
      "opx", &minerals::SLB_2024_nonnegative_endmembers::opx);
  SLB_2024_nonnegative_endmembers.def(
      "plg", &minerals::SLB_2024_nonnegative_endmembers::plg);
  SLB_2024_nonnegative_endmembers.def(
      "ppv", &minerals::SLB_2024_nonnegative_endmembers::ppv);
  SLB_2024_nonnegative_endmembers.def(
      "pv", &minerals::SLB_2024_nonnegative_endmembers::pv);
  SLB_2024_nonnegative_endmembers.def(
      "ri", &minerals::SLB_2024_nonnegative_endmembers::ri);
  SLB_2024_nonnegative_endmembers.def(
      "wa", &minerals::SLB_2024_nonnegative_endmembers::wa);
}
} // namespace burnman::python
